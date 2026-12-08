"""Draw real section stacks from retained coordinates, with no expression reanalysis.

For three completed graphs, recover poses from the retained edge transforms and
require per-section deviations to match the existing results. Other brain stacks
use provider-registered references. Heart/MOB histology uses display layers only:
unknown depths and donor assignments are never turned into a reconstructed volume.
"""
import argparse
import json
from pathlib import Path
import sys

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_hex
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial import Delaunay, cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "analysis")]
import common3d as c3
from poisest.graph import chain, solve_graph

CMAP = LinearSegmentedColormap.from_list("sections", ["#355c96", "#238fa7", "#5dc6ad", "#e6b45d"])
POLICIES = {"raw_uniform": "Before QC · uniform graph", "expression_uniform": "After expression QC · uniform graph",
            "registered": "Provider-registered reference"}
BRAIN_DATASETS = ["AllenMERFISH", "Zhuang-ABCA-2", "Zhuang-ABCA-4", "Zhuang-ABCA-1", "Zhuang-ABCA-3"]
# Individual assignments follow Eggplant's human_developmental_heart notebook.
HEART_GROUPS = [[f"V10F24-105_{letter}1" for letter in "ABCD"],
                ["V10B01-014_A1", "V10S28-368_D1", "V10S28-371_A1"]]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
                     "axes.titleweight": "normal", "savefig.facecolor": "white"})


def read_xy(root, dataset, section, index):
    with h5py.File(root / "data" / dataset / "bins100" / f"{section}.h5ad") as f:
        xy, reference = f["obsm/spatial"][()], f["obsm/spatial_ref"][()]
    if dataset != "AllenMERFISH":
        rng = np.random.default_rng(index)
        angle = rng.uniform(0, 2*np.pi)
        r = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        xy = c3.apply((r, xy.mean(0)+rng.uniform(-2000, 2000, 2)), xy-xy.mean(0))
    assert xy.shape == reference.shape and np.isfinite(xy).all() and np.isfinite(reference).all()
    return xy, reference


def brain_data(dataset, data_root):
    root = data_root if dataset in ("AllenMERFISH", "Zhuang-ABCA-1", "Zhuang-ABCA-3") else ROOT
    graph = ROOT / "results" / ("26_ablation_AllenMERFISH_v0.6_fgw" if dataset == "AllenMERFISH"
                                else f"26_ablation_{dataset}_v0.6")
    if dataset in ("Zhuang-ABCA-1", "Zhuang-ABCA-3"):
        c3.ROOT = root
        sec = c3.sections(dataset).copy()
        native, reference = zip(*(read_xy(root, dataset, name, i) for i, name in enumerate(sec.section)))
        variants = {"registered": reference}
    else:
        prior = pd.read_csv(graph / "sections.csv")
        prior = prior[prior.aligner.eq("fgw_correct")]
        sec = prior[prior.policy.eq("raw_uniform")].sort_values("idx").reset_index(drop=True)
        assert sec.idx.tolist() == list(range(len(sec)))
        native, reference = zip(*(read_xy(root, dataset, name, i) for i, name in enumerate(sec.section)))
        n = len(sec)
        anchor = int(sec.loc[sec.is_anchor, "idx"].item()) if "is_anchor" in sec else n//2
        anchor_pose = c3.fit_rigid(native[anchor], reference[anchor], False)
        rows = pd.read_csv(graph / "edges.csv")
        rows = rows[rows.aligner.eq("fgw_correct")]
        transforms = {}
        for row in rows.itertuples():
            with np.load(graph / "edges" / f"fgw_correct__{row.i:03d}_{row.j:03d}.npz") as z:
                transforms[(row.i, row.j)] = {v:(z[f"R_{v}"], z[f"t_{v}"]) for v in ("raw", "expression")}
        init = chain(n, anchor, anchor_pose, {k:v["raw"] for k,v in transforms.items() if k[1] == k[0]+1})
        variants = {}
        for policy in ("raw_uniform", "expression_uniform"):
            variant = policy.split("_")[0]
            edges = [(int(r.i), int(r.j), *transforms[(r.i, r.j)][variant], 1.) for r in rows.itertuples()]
            poses = solve_graph(n, anchor, anchor_pose, edges, init)
            positions = [c3.apply(poses[i], x) for i,x in enumerate(native)]
            observed = [np.median(np.linalg.norm(x-y, axis=1)) for x,y in zip(positions, reference)]
            expected = prior[prior.policy.eq(policy)].sort_values("idx").reference_deviation_um
            np.testing.assert_allclose(observed, expected, rtol=1e-6, atol=1e-4)
            variants[policy] = positions
        variants["registered"] = reference
    assert np.all(np.diff(sec.z_um) > 0)
    return dict(name=dataset, sections=sec.section.tolist(), z=sec.z_um.to_numpy()/1000,
                variants={k:[x/1000 for x in v] for k,v in variants.items()}, unit="mm")


def outline(xy):
    """Display boundary of the sampled bins; reject long bridges across tissue gaps."""
    distance = np.median(cKDTree(xy).query(xy, k=2)[0][:, 1])
    triangles = Delaunay(xy).simplices
    lengths = np.linalg.norm(xy[triangles]-xy[np.roll(triangles, 1, axis=1)], axis=2)
    triangles = triangles[lengths.max(1) <= 2.6*distance]
    edges = np.sort(np.concatenate([triangles[:, [0,1]], triangles[:, [1,2]], triangles[:, [2,0]]]), axis=1)
    edges, counts = np.unique(edges, axis=0, return_counts=True)
    return xy[edges[counts == 1]]


def draw_stack(ax, positions, depths, *, gap=1., limits=None, title="", labels=True):
    z = (depths-depths.min())*gap
    for i, (xy, zi) in enumerate(zip(positions, z)):
        color = CMAP(i/max(1, len(positions)-1))
        ax.scatter(xy[:,0], xy[:,1], np.full(len(xy), zi), s=.55, color=color,
                   alpha=.36, linewidths=0, depthshade=False, rasterized=True)
        boundary = outline(xy)
        segments = np.concatenate([boundary, np.full((*boundary.shape[:2], 1), zi)], axis=2)
        ax.add_collection3d(Line3DCollection(segments, colors=[color], linewidths=.45, alpha=.85, rasterized=True))
    xy = np.concatenate(positions)
    lo, hi = (xy.min(0), xy.max(0)) if limits is None else limits
    pad = (hi-lo)*.04
    zmax = max(float(np.ptp(z)), .3)
    ax.set(xlim=(lo[0]-pad[0], hi[0]+pad[0]), ylim=(lo[1]-pad[1], hi[1]+pad[1]), zlim=(-.04*zmax, zmax*1.04))
    # Wide, shallow series otherwise push their z labels outside the panel.
    ax.set_box_aspect((*(hi-lo), zmax), zoom=.83)
    ax.view_init(elev=23, azim=-56)
    ax.set_proj_type("ortho")
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill=False
        axis.pane.set_edgecolor((1,1,1,0))
        axis.line.set_color("#a8b4bd")
        axis.set_major_locator(plt.MaxNLocator(3))
    ax.tick_params(labelsize=7, pad=0, colors="#667582")
    if labels:
        ax.set_xlabel("x (mm)", labelpad=8, fontsize=8)
        ax.set_ylabel("y (mm)", labelpad=8, fontsize=8)
        # A horizontal label stays legible even for very shallow 3D stacks.
        ax.text2D(.5,.95,"z: depth from first section (mm)" if gap == 1 else f"z: depth × {gap:g} for display",
                  transform=ax.transAxes,ha="center",va="top",fontsize=8,color="#526775")
    else:
        ax.set_xticks([]);ax.set_yticks([]);ax.set_zticks([])
    ax.set_title(title, fontsize=11, pad=3)


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=220, bbox_inches="tight", pad_inches=.18)
    plt.close(fig)


def brain_figures(data, out):
    selected = "expression_uniform" if "expression_uniform" in data["variants"] else "registered"
    positions = data["variants"][selected]
    fig = plt.figure(figsize=(12, 8))
    for j, (gap, caption) in enumerate([(1., "Recorded section spacing"), (2.5, "Layers separated for display")]):
        ax = fig.add_subplot(1,2,j+1, projection="3d")
        draw_stack(ax, positions, data["z"], gap=gap, title=caption)
    fig.suptitle(f"{data['name']}  |  {len(positions)} sections stacked in 3D", fontsize=18, y=.98)
    fig.text(.5,.915, POLICIES[selected]+" · one animal · color follows section order", ha="center", fontsize=10, color="#526775")
    fig.text(.5,.04, "Left: recorded depth relative to the first section. Right: depth expanded 2.5×; x/y coordinates are unchanged.",
             ha="center", fontsize=9, color="#526775")
    fig.subplots_adjust(left=.01,right=.99,top=.88,bottom=.10,wspace=.02)
    save(fig, out, data["name"]+"_stack")
    if len(data["variants"]) > 1:
        allxy = np.concatenate([np.concatenate(v) for v in data["variants"].values()])
        fig = plt.figure(figsize=(15, 7))
        for j, (policy, positions) in enumerate(data["variants"].items()):
            ax=fig.add_subplot(1,3,j+1,projection="3d")
            draw_stack(ax, positions, data["z"], limits=(allxy.min(0),allxy.max(0)), title=POLICIES[policy])
        fig.suptitle(f"{data['name']}  |  Same sections, same camera, same axis limits", fontsize=16, y=.98)
        fig.text(.5,.055,"Retained FGW edges and the same uniform graph solver. The provider reference is an evaluation reference, not error-free truth.",
                 ha="center", fontsize=9, color="#526775")
        fig.subplots_adjust(left=.01,right=.99,top=.87,bottom=.13,wspace=.01)
        save(fig, out, data["name"]+"_comparison")


def brain_overview(datasets, out):
    fig = plt.figure(figsize=(16, 7))
    for i, data in enumerate(datasets):
        selected = "expression_uniform" if "expression_uniform" in data["variants"] else "registered"
        ax = fig.add_subplot(1, len(datasets), i+1, projection="3d")
        draw_stack(ax, data["variants"][selected], data["z"], labels=False,
                   title=f"{data['name']}\n{len(data['sections'])} sections")
        ax.text2D(.5, .06, "Expression QC" if selected != "registered" else "Provider reference",
                  transform=ax.transAxes, ha="center", fontsize=9, color="#526775")
    fig.suptitle("Five brain series  |  Each animal shown separately", fontsize=19, y=.94)
    fig.text(.5, .84, "Recorded section depths · blue to gold follows section order · panels use independent scales",
             ha="center", color="#526775")
    fig.text(.5, .12, "All sections retained in each existing study subset; no new alignment or QC is run for these views.",
             ha="center", color="#526775", fontsize=10)
    fig.subplots_adjust(left=.01,right=.99,top=.82,bottom=.18,wspace=.02)
    save(fig, out, "brain_series_overview")


def histology(path):
    with h5py.File(path) as f:
        library = next(iter(f["uns/spatial"].values()))
        rgb = library["images/hires"][()]
        scale = float(library["scalefactors/tissue_hires_scalef"][()])
    if np.issubdtype(rgb.dtype, np.floating):
        assert rgb.min() >= 0 and rgb.max() <= 1
        rgb = np.round(rgb*255).astype(np.uint8)
    assert rgb.ndim == 3 and rgb.shape[2] in (3, 4) and scale > 0
    height, width = rgb.shape[:2]
    texture = Image.fromarray(rgb).convert("RGB")
    texture.thumbnail((240, 240), Image.Resampling.LANCZOS)
    return np.asarray(texture)/255, np.array([width, height])/scale/1000


def histology_layers(ax, paths, title):
    images = [histology(path) for path in paths]
    extent = np.max([size for _, size in images], axis=0)
    for i, ((rgb, size), path) in enumerate(zip(images, paths)):
        h, w = rgb.shape[:2]
        x, y = np.meshgrid(np.linspace(-size[0]/2, size[0]/2, w),
                           np.linspace(size[1]/2, -size[1]/2, h))
        ax.plot_surface(x, y, np.full_like(x, i), facecolors=rgb,
                        rstride=1, cstride=1, shade=False, linewidth=0,
                        antialiased=False, rasterized=True)
        frame = np.array([[-1, -1], [-1, 1], [1, 1], [1, -1], [-1, -1]])*size/2
        ax.plot(frame[:,0], frame[:,1], np.full(5, i), color="#b0bdc8", lw=.6)
        ax.text(-extent[0]*.56, -extent[1]*.55, i, path.stem, ha="right", va="center",
                fontsize=8, color="#324f64")
    ax.set(xlim=(-extent[0]*.78, extent[0]*.55), ylim=(-extent[1]*.58, extent[1]*.58),
           zlim=(-.3, len(paths)-.7))
    ax.set_box_aspect((extent[0]*1.33, extent[1]*1.16, extent.max()*.55*len(paths)))
    ax.view_init(elev=24, azim=-58)
    ax.set_proj_type("ortho")
    ax.set_axis_off()
    ax.set_title(title, fontsize=13, pad=1)


def histology_figures(dataset, data_root, out):
    base = data_root/"data/external_landmarks/eggplant/original"
    if dataset == "heart_visium":
        groups, folder = HEART_GROUPS, "human-developmental-heart"
        titles = ["Individual 0 · 4 sections", "Individual 1 · 3 sections"]
        heading = "Human developing heart  |  Native H&E sections in 3D"
        subtitle = "Visium · two individuals shown separately · display layers, not a registered reconstruction"
        name = "heart_visium_display_layers"
    else:
        groups = [[f"Rep{i}_MOB" for i in range(start,start+6)] for start in (1,7)]
        folder = "mob"
        titles = ["File numbers 1–6", "File numbers 7–12"]
        heading = "Mouse olfactory bulb  |  Native H&E section gallery"
        subtitle = "ST1K · animal assignments and physical section order unresolved · columns are display groups only"
        name = "mob_st1k_display_layers"
    fig = plt.figure(figsize=(13, 10 if dataset == "heart_visium" else 12))
    for j, (names, title) in enumerate(zip(groups, titles)):
        paths = [base/folder/"curated"/f"{sample}.h5ad" for sample in names]
        histology_layers(fig.add_subplot(1,2,j+1,projection="3d"), paths, title)
    fig.suptitle(heading, fontsize=19, y=.98)
    fig.text(.5,.925, subtitle, ha="center", fontsize=10, color="#526775")
    fig.text(.5,.045, "Images centred for display; equal layer spacing. No registration, rotation fitting, or landmark fitting.\n"
             "x/y use source-image pixel extents; layer positions do not encode physical depth. Source: Eggplant / Zenodo 5659105.",
             ha="center", fontsize=9, color="#526775", linespacing=1.6)
    fig.subplots_adjust(left=.05,right=.99,top=.885,bottom=.1,wspace=.05)
    save(fig,out,name)
    print(dataset, sum(map(len,groups)), "native images rendered as display layers", flush=True)
    return name


def interactive(datasets, static_names, out, plotly_js):
    """Offline viewer; fixed per-section sampling is identical across pose variants."""
    payload=[]
    for data in datasets:
        n = len(data["sections"])
        first = next(iter(data["variants"].values()))
        indices = [np.sort(np.random.default_rng(4600+i).choice(len(x), min(600, len(x)), replace=False))
                   for i,x in enumerate(first)]
        variants = {k:[np.round(x[ind],4).tolist() for x,ind in zip(v,indices)]
                    for k,v in data["variants"].items()}
        allxy=np.concatenate([np.concatenate(v) for v in data["variants"].values()])
        payload.append(dict(name=data["name"], sections=data["sections"],
                            z=np.round(data["z"]-data["z"].min(),6).tolist(),
                            colors=[to_hex(CMAP(i/max(1,n-1))) for i in range(n)],
                            variants=variants, limits=[allxy.min(0).tolist(), allxy.max(0).tolist()],
                            bins=sum(map(len,first)), rendered=sum(map(len,indices))))
    cards="\n".join(f'<article><a href="{name}.png"><img loading="lazy" src="{name}.png" alt="{name.replace("_", " ")}"></a>'
                     f'<p>{name.replace("_", " ")} · <a href="{name}.png">PNG</a> · <a href="{name}.pdf">PDF</a></p></article>'
                     for name in static_names)
    template='''<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AlignQC · 三维切片堆叠</title><link rel="icon" href="data:,">
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f7fa;color:#233c50;font:15px system-ui,sans-serif}
main{max-width:1380px;margin:auto;padding:28px}h1{font-size:30px;margin:0 0 10px}p{line-height:1.7}
.controls{display:flex;gap:20px;align-items:end;flex-wrap:wrap;background:white;padding:20px;border-radius:12px}
label{display:flex;flex-direction:column;gap:6px;font-size:14px}select,button{font:inherit;padding:8px;border:1px solid #becdd7;border-radius:6px;background:white;color:inherit}
input{width:170px;accent-color:#238fa7}button{cursor:pointer}a{color:#16799c}#plot{height:70vh;min-height:520px;background:white;margin:16px 0;border-radius:12px}
#status{font-variant-numeric:tabular-nums}#gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(400px,1fr));gap:18px}
article{background:white;border-radius:10px;padding:14px}article img{width:100%;height:auto}article p{font-size:13px;margin:8px 0}
@media(max-width:650px){main{padding:16px}#gallery{grid-template-columns:1fr}#plot{min-height:420px}}
</style><main>
<h1>把切片放回三维空间</h1>
<p>各个脑系列分开查看。拖动旋转、滚轮缩放；颜色由蓝到金表示切片顺序。坐标版本可切换，切换时保留视角与坐标范围。</p>
<div class="controls">
<label>脑系列<select id="dataset"></select></label>
<label>坐标版本<select id="variant"></select></label>
<label>层间距：<span id="gapLabel">1.0×（记录深度）</span><input id="gap" type="range" min="1" max="4" step="0.1" value="1"></label>
<button id="reset">重置视角</button><a href="#gallery">查看全部静态图</a></div>
<div id="plot"></div><p id="status" role="status"></p>
<p>1× 保留记录的层间距，深度从首片算起；放大只改变展示用的 z 轴。交互版每片固定抽取最多 600 个 bins，全部切片均保留；PNG / PDF 使用全部 bins。作者参考坐标是评价参考，不能视为无误差真值。</p>
<h2>全部静态图</h2><p>脑图来自既有图结果或作者参考坐标。心脏按两位供体分开；嗅球动物归属和物理顺序未核实。两套 H&E 图仅为等间距分层展示，尚未配准。</p>
<div id="gallery">__CARDS__</div></main>
<script>__PLOTLY__</script><script>
const datasets=__DATA__, labels=__LABELS__;
const ds=document.getElementById('dataset'), variant=document.getElementById('variant'), gap=document.getElementById('gap'), plot=document.getElementById('plot');
datasets.forEach((d,i)=>ds.add(new Option(`${d.name} · ${d.sections.length} 层`,i)));
const initialCamera={eye:{x:.95,y:-1.2,z:.8},projection:{type:'orthographic'}};
function selectDataset(){
  variant.replaceChildren();
  const d=datasets[Number(ds.value)];
  Object.keys(d.variants).forEach(k=>variant.add(new Option(labels[k],k)));
  variant.value=d.variants.expression_uniform?'expression_uniform':'registered';
  return render(true);
}
async function render(reset=false){
  const d=datasets[Number(ds.value)], factor=Number(gap.value), positions=d.variants[variant.value];
  const traces=positions.map((p,i)=>({type:'scatter3d',mode:'markers',name:d.sections[i],
    x:p.map(v=>v[0]), y:p.map(v=>v[1]), z:p.map(()=>d.z[i]*factor),
    marker:{size:1.8,color:d.colors[i],opacity:.68},
    hovertemplate:`${d.sections[i]}<br>Recorded depth: ${d.z[i].toFixed(3)} mm<br>x: %{x:.3f} mm<br>y: %{y:.3f} mm<extra></extra>`}));
  const widths=d.limits[1].map((v,i)=>v-d.limits[0][i]), height=Math.max(d.z.at(-1)*factor,.3);
  const maximum=Math.max(...widths,height);
  const zoom=!reset&&plot._stackDataset===ds.value?plot.layout.scene.aspectratio.x/plot._stackBaseX:1;
  const axis=(i,title)=>({title,range:[d.limits[0][i]-.04*widths[i],d.limits[1][i]+.04*widths[i]],showbackground:false,gridcolor:'#e4edf1',zeroline:false});
  const camera=!reset&&plot.layout?plot.layout.scene.camera:structuredClone(initialCamera);
  document.getElementById('gapLabel').textContent=factor.toFixed(1)+'×'+(factor===1?'（记录深度）':'（展示间距）');
  document.getElementById('status').textContent=`${d.name} · ${d.sections.length} 张切片 · 原始 ${d.bins.toLocaleString()} bins / 当前显示 ${d.rendered.toLocaleString()} bins · ${labels[variant.value]}`;
  await Plotly.react(plot,traces,{margin:{l:0,r:0,t:25,b:0},showlegend:false,
    title:{text:`${d.name} · ${labels[variant.value]}`,font:{size:16}},paper_bgcolor:'white',
    scene:{xaxis:axis(0,'x (mm)'),yaxis:axis(1,'y (mm)'),
      zaxis:{title:factor===1?'Depth from first section (mm)':`Depth × ${factor.toFixed(1)} (display)`,range:[-.04*height,height*1.04],showbackground:false,gridcolor:'#e4edf1',zeroline:false},
      aspectmode:'manual',aspectratio:{x:widths[0]/maximum*zoom,y:widths[1]/maximum*zoom,z:height/maximum*zoom},camera},
    uirevision:reset?Date.now():ds.value},
    {responsive:true,displaylogo:false,scrollZoom:true,toImageButtonOptions:{filename:d.name+'_3D',format:'png',scale:2}});
  plot._stackBaseX=widths[0]/maximum;plot._stackDataset=ds.value;
}
ds.addEventListener('change',selectDataset);variant.addEventListener('change',()=>render());
gap.addEventListener('change',()=>render());document.getElementById('reset').addEventListener('click',()=>render(true));
window.stackViewerReady=selectDataset();
</script></html>'''
    for token,value in [("__CARDS__",cards),("__PLOTLY__",plotly_js.read_text()),
                        ("__DATA__",json.dumps(payload,separators=(",",":"))),
                        ("__LABELS__",json.dumps(POLICIES,ensure_ascii=False))]:
        template=template.replace(token,value)
    (out/"index.html").write_text(template,encoding="utf-8")


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root",type=Path,required=True)
    parser.add_argument("--output",type=Path,default=ROOT/"results/46_slice_stacks")
    parser.add_argument("--dataset",action="append",choices=BRAIN_DATASETS+["heart_visium","mob_st1k"])
    parser.add_argument("--plotly-js",type=Path,help="Existing plotly.min.js to embed in a fully offline HTML viewer")
    args=parser.parse_args(argv)
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    datasets=args.dataset or BRAIN_DATASETS+["heart_visium","mob_st1k"]
    brains, static_names = [], []
    for dataset in datasets:
        if dataset in BRAIN_DATASETS:
            data=brain_data(dataset,args.data_root.resolve())
            status = "cached graph deviations verified" if len(data["variants"])>1 else "provider reference only"
            print(dataset,len(data["sections"]),"sections;",status,flush=True)
            brain_figures(data,out)
            brains.append(data)
            static_names.append(dataset+"_stack")
            if len(data["variants"])>1:
                static_names.append(dataset+"_comparison")
        else:
            static_names.append(histology_figures(dataset,args.data_root.resolve(),out))
    if len(brains)==5:
        brain_overview(brains,out)
        static_names.insert(0,"brain_series_overview")
    if args.plotly_js and brains:
        interactive(brains,static_names,out,args.plotly_js)
        print("Offline interactive viewer:",out/"index.html",flush=True)


if __name__=="__main__":
    main()
