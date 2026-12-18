"""Figure 1. Redraw the StudyForrest workflow from the archived plotting arrays."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.sax.saxutils import escape
import csv
import json
import os
import shutil
import subprocess

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Wedge, Polygon, FancyArrowPatch
from matplotlib.transforms import Bbox
import numpy as np


HERE = Path(__file__).resolve().parent
W, H = 468, 440  # PDF points. Match the 6.5-inch text block and Figure 4.
INK, SLATE, RULE = "#172E3A", "#546973", "#CEDADD"
BLUE, ORANGE = "#00689A", "#A84C0A"
TITLE = "Visual response geometry and cross-direction position decoding in StudyForrest"
DPI = 1200
NAME = "study_workflow_main2"


def load_arrays():
    path = HERE/"workflow_data.npz"
    manifest = json.loads((HERE/"figure_provenance.json").read_text())
    assert sha256(path.read_bytes()).hexdigest() == manifest["measured_arrays_sha256"]
    with np.load(path, allow_pickle=False) as raw:
        a = {key:raw[key] for key in ("anatomy","parcels","selected","traces","centroids",
                                      "distances","bars","roi_rows")}
    assert a["traces"].shape == (80, 2) and a["centroids"].shape == (162, 16)
    assert a["distances"].shape == (2,16,16) and a["bars"].shape == (2,2)
    assert list(a["selected"]) == [12,516] and list(a["roi_rows"]) == [11,96]
    np.testing.assert_allclose(a["traces"].reshape(5,16,2).mean(0).T, a["centroids"][a["roi_rows"]])
    assert abs(a["traces"]).max() < 1.4 and a["distances"].max() <= 1.05
    with (HERE/"sources/group_geometry.csv").open() as src:
        lengths = {r["direction"]:float(r["observed"]) for r in csv.DictReader(src)
                   if r["subject"]=="group" and r["metric"]=="fullrun_scaled_h1"}
    np.testing.assert_allclose(np.diff(a["bars"]).ravel(),
                               [lengths["retmapclw"],lengths["retmapccw"]],atol=1e-6)
    assert .43 < a["bars"][0,0] < .61 < a["bars"][0,1] < .77
    return a


def style():
    # Inlined presentation settings for the fixed-size release artwork.
    mpl.rc("font", size=7.4)
    mpl.rc("figure", dpi=200)
    mpl.rc("axes", linewidth=.6)
    mpl.rc("patch", linewidth=.6)
    mpl.rc("lines", linewidth=1.2)
    mpl.rc("xtick", labelsize=7)
    mpl.rc("ytick", labelsize=7)
    mpl.rc("axes.spines", right=False, top=False)
    mpl.rcParams.update({
        "font.family":"DejaVu Sans", "text.color":INK, "axes.labelcolor":INK,
        "axes.edgecolor":SLATE, "xtick.color":INK, "ytick.color":INK,
        "axes.linewidth":.58, "xtick.major.width":.55, "ytick.major.width":.55,
        "xtick.major.size":2.3, "ytick.major.size":2.3,
        "xtick.major.pad":1.8, "ytick.major.pad":1.8, "axes.labelpad":2.2,
        "figure.facecolor":"white", "savefig.bbox":None, "svg.fonttype":"none",
        "svg.hashsalt":"StudyForrest.workflow.20261217", "mathtext.fontset":"dejavusans",
        "pdf.fonttype":42, "svg.image_inline":True, "axes.unicode_minus":True})


def mds(dist):
    # Classical scaling for the picture only. All inclusions below use the full distances.
    J = np.eye(16)-np.ones((16,16))/16
    val,vec = np.linalg.eigh(-.5*J@np.square(dist)@J)
    pts = vec[:,-2:]*np.sqrt(val[-2:])
    phi = np.arctan2(pts[0,1],pts[0,0])
    pts = pts@np.array([[np.cos(phi),-np.sin(phi)],[np.sin(phi),np.cos(phi)]])
    if pts[1,1] > 0:
        pts[:,1] *= -1
    return pts


def draw(a):
    style()
    fig = plt.figure(figsize=(W/72,H/72),dpi=180)
    def axes(x,y,w,h,tag):
        ax = fig.add_axes([x/W,1-(y+h)/H,w/W,h/H])
        ax.set_gid(tag)
        return ax

    def text(x,y,string,size=7.4,bold=False,align="center",color=INK,**kw):
        return fig.text(x/W,1-y/H,string,ha=align,va="center",fontsize=size,
                        weight="bold" if bold else "normal",color=color,**kw)

    def heading(x,y,key,title):
        text(x,y,key,11,True,"left",gid="letter-"+key)
        text(x+18,y,title,8.7,True,"left",gid="title-"+key)

    def line(x1,y1,x2,y2,col=RULE,lw=.6):
        fig.add_artist(Line2D([x1/W,x2/W],[1-y1/H,1-y2/H],transform=fig.transFigure,
                              lw=lw,color=col,solid_capstyle="butt"))

    def arrow(x1,y1,x2,y2,col=SLATE):
        fig.add_artist(FancyArrowPatch((x1/W,1-y1/H),(x2/W,1-y2/H),
                       transform=fig.transFigure,arrowstyle="-|>",shrinkA=0,shrinkB=0,
                       mutation_scale=7.4,linewidth=.85,color=col))

    def hidden(ax):
        ax.set_aspect("equal")
        ax.axis("off")

    def frame(ax):
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(.43)

    # a–c. Native anatomy, two traces, and the same rows in the position means.
    heading(5,11,"a","Visual parcels")
    heading(135,11,"b","Residual BOLD (%)")
    heading(296,11,"c","Position averages")
    ax = axes(10,25,104,108,"a-native-axial")
    hidden(ax)
    brain,reg = a["anatomy"],a["parcels"]
    hi = np.percentile(brain[brain>2],99.6)
    intensity = np.clip(brain/hi,0,1)
    ax.imshow(np.dstack([intensity]*3+[np.clip(brain/3,0,1)]),origin="lower",interpolation="bilinear")
    overlay = np.zeros((*reg.shape,4))
    valid = reg>0
    overlay[valid,:3] = to_rgb("#62AAA2")
    overlay[valid,3] = .37+.12*(reg[valid]%3)
    for j,col in zip(a["selected"],[BLUE,ORANGE]):
        overlay[reg==j,:3] = to_rgb(col)
        overlay[reg==j,3] = 1
    ax.imshow(overlay,origin="lower",interpolation="nearest")
    for j in a["selected"]:
        ax.contour((reg==j).astype(float),levels=[.5],colors="white",linewidths=.4)
    text(12,39,"L",7,True)
    text(112,39,"R",7,True)
    text(62,147,"Participant 01")
    arrow(117,78,133,78)
    for j,(y,col,name) in enumerate([(34,BLUE,"L Vis 12"),(92,ORANGE,"R Vis 16")]):
        ax = axes(158,y,118,35,"b-trace-"+str(j))
        for i in [1,3]:
            ax.axvspan(16*i+.5,16*(i+1)+.5,color="#E8EFF2",lw=0)
        ax.axhline(0,lw=.42,color="#9BADB6")
        ax.plot(np.arange(1,81),a["traces"][:,j],color=col,lw=.85)
        ax.set(xlim=(.5,80.5),ylim=(-1.4,1.4),yticks=[-1,0,1])
        text(158,y-6,name,7.4,True,"left",col)
        if j==0:
            ax.set_xticks([])
            ax.spines["bottom"].set_visible(False)
        else:
            ax.set_xticks([1,16,32,48,64,80])
    text(217,147,"Frame")
    arrow(282,78,295,78)
    ax = axes(334,32,99,95,"c-position-averages")
    cmap = LinearSegmentedColormap.from_list("BOLD",["#24679A","#FCFBF7","#AE521F"])
    ax.pcolormesh(np.arange(17)+.5,np.arange(163)+.5,a["centroids"],cmap=cmap,
                  vmin=-1.5,vmax=1.5,antialiased=False,edgecolors="face",linewidth=.012)
    ax.set(xlim=(.5,16.5),ylim=(162.5,.5),xticks=[1,4,8,12,16],yticks=[1,41,81,121,162],
           ylabel="Visual parcel")
    frame(ax)
    ax.axhline(81.5,color=SLATE,lw=.4)
    for r,col in zip(a["roi_rows"],[BLUE,ORANGE]):
        ax.plot([.17],[r+1],marker=">",ms=4.2,mec="none",color=col,clip_on=False,zorder=5)
    cb = axes(441,33,4,93,"c-bold-colour-scale")
    # Continuous colour keys avoid seams between thin vector strips in PDF viewers.
    cb.imshow(np.linspace(-1.5,1.5,512)[:,None],extent=(0,1,-1.5,1.5),aspect="auto",
              origin="lower",cmap=cmap,vmin=-1.5,vmax=1.5,interpolation="nearest")
    cb.set(xticks=[],yticks=[-1.5,0,1.5],yticklabels=["−1.5","0","1.5"])
    cb.yaxis.tick_right()
    cb.tick_params(length=0,pad=2)
    frame(cb)
    text(443,24,"%",7)
    text(383.5,147,"Wedge position")

    # One shared transition. No line from the example in c to either analysis.
    line(5,167,218,167)
    line(250,167,463,167)
    coords=[(-4,157),(4,157),(4,165),(10,165),(0,176),(-10,165),(-4,165)]
    fig.add_artist(Polygon([(.5+x/W,1-y/H) for x,y in coords],closed=True,fc=SLATE,
                           ec="none",transform=fig.transFigure,gid="shared-transition"))

    # d. Same clockwise distance scale, orientation and palette as Figure 2a.
    heading(5,190,"d","Loop persistence in rotating-wedge responses")
    text(55,210,"CW distances",7.4,True)
    text(195,210,"Vietoris–Rips filtration (CW)",7.4,True)
    text(390,210,"H₁ persistence intervals",7.4,True)
    dist = a["distances"][0]
    ax = axes(27,238,66,66,"d-clockwise-distances")
    ax.pcolormesh(np.arange(17)+.5,np.arange(17)+.5,dist,cmap="viridis",vmin=0,vmax=1.05,
                  edgecolors="face",linewidth=.20,antialiased=False)
    ticks=[1,4,8,12,16]
    ax.set(xlim=(.5,16.5),ylim=(.5,16.5),aspect="equal",xticks=ticks,yticks=ticks,ylabel="Phase bin")
    frame(ax)
    ca = axes(34,221,52,3.2,"d-distance-colour-scale")
    ca.imshow(np.linspace(0,1.05,512)[None,:],extent=(0,1.05,0,1),aspect="auto",
              origin="lower",cmap="viridis",vmin=0,vmax=1.05,interpolation="nearest")
    ca.set(xticks=[0,.5,1],yticks=[])
    ca.tick_params(length=1.5,pad=1)
    frame(ca)
    text(60,325,"Phase bin")
    arrow(97,270,107,270)
    pts=mds(dist)
    bound=np.max(abs(pts))*1.09
    for idx,(x,r) in enumerate(zip([110,168,226],[.43,.61,.77])):
        ax=axes(x,242,55,55,"d-rips-"+str(idx))
        hidden(ax)
        ax.set(xlim=(-bound,bound),ylim=(-bound,bound))
        for tri in combinations(range(16),3):
            if max(dist[i,j] for i,j in combinations(tri,2))<=r:
                ax.add_patch(Polygon(pts[list(tri)],fc="#C1DEE8",ec="none",alpha=.38))
        for i,j in combinations(range(16),2):
            if dist[i,j] <= r:
                ax.plot(*pts[[i,j]].T,color=BLUE,lw=.5,alpha=.76)
        ax.scatter(*pts.T,s=5.3,color=INK,zorder=3)
        text(x+27.5,307,f"$r = {r:.2f}$")
    arrow(284,270,294,270)
    ax=axes(333,230,128,74,"d-persistence-intervals")
    ax.set(xlim=(.38,.82),ylim=(-.52,1.76),xticks=[.4,.5,.6,.7,.8],
           yticks=[1,0],yticklabels=["CW","CCW"],ylabel="Rotation direction")
    ax.set_axisbelow(True)
    ax.grid(axis="x",color="#DCE5E9",lw=.45)
    for (birth,death),y in zip(a["bars"],[1,0]):
        ax.hlines(y,birth,death,color=BLUE,lw=1.75)
        for v,closed in [(birth,True),(death,False)]:
            ax.plot(v,y,marker="o",ms=4.3,mew=.95,mfc=BLUE if closed else "white",
                    mec=BLUE,linestyle="none",zorder=4)
            ax.annotate(f"{v:.4f}",(v,y),xytext=(0,6),textcoords="offset points",
                        ha="center",va="bottom",fontsize=7,color=INK)
    text(397,325,"Filtration threshold, $r$")
    line(5,338,463,338)

    # e. Separate fits in opposite sweep directions, with task-specific outputs.
    top_artists = [*fig.axes, *fig.texts, *fig.artists]
    heading(5,352,"e","Cross-direction position decoding")
    line(234,367,234,434)
    text(116,374,"Rotating wedge",7.4,True,color=BLUE)
    text(351,374,"Radial ring",7.4,True,color=ORANGE)
    line(8,374,76,374)
    line(156,374,226,374)
    line(242,374,318,374)
    line(384,374,460,374)

    def icon(cx,tag,r=17.5):
        ax=axes(cx-r,401-r,2*r,2*r,tag)
        hidden(ax)
        ax.set(xlim=(-1.1,1.1),ylim=(-1.1,1.1))
        return ax

    def field(ax):
        ax.add_patch(Circle((0,0),.97,fc="#F5F8F9",ec="#A8B9C0",lw=.65))
        ax.add_patch(Circle((0,0),.036,fc=INK,ec="none",zorder=5))

    def move(ax,start,end,col):
        ax.add_patch(FancyArrowPatch(start,end,arrowstyle="-|>",linewidth=.95,
                     mutation_scale=6.4,color=col,shrinkA=0,shrinkB=0,zorder=6))

    def exchange(x1,x2):
        arrow(x1,399,x2,399)
        arrow(x2,403,x1,403)

    for cx,cw,label in [(32,True,"Clockwise"),(102,False,"Counterclockwise")]:
        ax=icon(cx,"e-"+label)
        field(ax)
        angle=58 if cw else 122
        for centre,col in [(angle+(45 if cw else -45),"#B3D4E3"),(angle,BLUE)]:
            ax.add_patch(Wedge((0,0),.92,centre-11.25,centre+11.25,fc=col,ec="none"))
        rad=np.deg2rad(np.linspace(285 if cw else 255,218 if cw else 322,30))
        x,y=.69*np.cos(rad),.69*np.sin(rad)
        ax.plot(x[:-3],y[:-3],color=BLUE,lw=.9)
        move(ax,(x[-6],y[-6]),(x[-1],y[-1]),BLUE)
        text(cx,430,label,7)
    exchange(58,76)
    arrow(137,401,155,401)
    ax=icon(192,"e-quadrant",19.5)
    ax.add_patch(Circle((0,0),.98,fc="#F2F7F9",ec=BLUE,lw=.75))
    ax.plot([-.98,.98],[0,0],lw=.65,color=BLUE)
    ax.plot([0,0],[-.98,.98],lw=.65,color=BLUE)
    for x,y,n in [(.40,.40,1),(-.40,.40,2),(-.40,-.40,3),(.40,-.40,4)]:
        ax.text(x,y,str(n),ha="center",va="center",fontsize=7)
    text(192,430,"Predicted quadrant",7,True)
    for cx,expand,label in [(266,True,"Expanding"),(330,False,"Contracting")]:
        ax=icon(cx,"e-"+label)
        field(ax)
        before,now=(.28,.79) if expand else (.79,.28)
        for rad,col in [(before,"#E6C6AD"),(now,ORANGE)]:
            ax.add_patch(Circle((0,0),rad,fc="none",ec=col,lw=1.45))
        v=np.array([1.,1.])/np.sqrt(2)
        normal=np.array([1.,-1.])*.05
        move(ax,tuple(v*before+normal),tuple(v*now+normal),INK)
        text(cx,430,label,7)
    exchange(290,306)
    arrow(355,401,372,401)
    for j,x in enumerate(np.linspace(382,446,16)):
        length=4 if j in (0,15) else 2
        line(x,401-length,x,401+length,ORANGE,.85)
    line(382,401,446,401,ORANGE,1)
    text(382,413,"1",7)
    text(446,413,"16",7)
    text(414,430,"Predicted radius rank",7,True)
    return fig, top_artists


def check_layout(fig):
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    boxes=[]
    def collect(artist):
        if not artist.get_visible() or not artist.get_text().strip():
            return
        box=artist.get_window_extent(renderer)
        if not fig.bbox.contains(*box.p0) or not fig.bbox.contains(*box.p1):
            raise ValueError("Off canvas: "+artist.get_text())
        boxes.append((artist.get_text(),box))
    for obj in fig.texts:
        collect(obj)
    for ax in fig.axes:
        for obj in ax.texts:
            collect(obj)
        if ax.axison:
            for obj in [ax.xaxis.label,ax.yaxis.label,*ax.get_xticklabels(),*ax.get_yticklabels()]:
                collect(obj)
    errors=[(a,b) for (a,x),(b,y) in combinations(boxes,2) if x.overlaps(y)]
    if errors:
        raise ValueError("Label overlap: "+str(errors))
    print(len(boxes),"visible labels checked")


def svg_to_pdf(svg,pdf,converter):
    # Use Matplotlib's own DejaVu Sans files regardless of system font availability.
    with TemporaryDirectory() as tmp:
        config=Path(tmp)/"fonts.conf"
        fonts=Path(mpl.get_data_path())/"fonts/ttf"
        config.write_text('<fontconfig><dir>'+escape(str(fonts))+'</dir><cachedir>'+
                          escape(tmp)+'</cachedir></fontconfig>')
        env=dict(os.environ,PANGOCAIRO_BACKEND="fc",FONTCONFIG_FILE=str(config),XDG_CACHE_HOME=tmp)
        subprocess.run([converter,"--format=pdf","--dpi-x=72","--dpi-y=72",
                        "--output",str(pdf),str(svg)],env=env,check=True)


def export(out,converter,preview):
    out.mkdir(exist_ok=True,parents=True)
    fig,top_artists=draw(load_arrays())
    check_layout(fig)
    if preview:
        fig.savefig(out/"preview.png",dpi=200)
        plt.close(fig)
        return
    svg=out/(NAME+".svg")
    pdf=out/(NAME+".pdf")
    fig.savefig(svg,dpi=DPI,metadata={"Date":None,"Title":TITLE})
    # Keep labels editable, with a sans-serif fallback for external SVG viewers.
    svg.write_text(svg.read_text(encoding="utf-8").replace("'DejaVu Sans'", "'DejaVu Sans', sans-serif"),encoding="utf-8")
    if converter:
        svg_to_pdf(svg,pdf,converter)
    else:
        fig.savefig(pdf,dpi=DPI,metadata={"CreationDate":None,"ModDate":None,"Title":TITLE})
    fig.savefig(out/(NAME+"_1200dpi.png"),dpi=DPI)
    fig.savefig(out/(NAME+"_1200dpi.jpg"),dpi=DPI,pil_kwargs={"quality":98,"subsampling":0})
    # Keep the original standalone panel export available without other panel content.
    for item in top_artists:
        item.set_visible(False)
    crop=dict(bbox_inches=Bbox.from_bounds(0,0,W/72,(H-340)/72),pad_inches=0,dpi=DPI)
    fig.savefig(out/"Panel_e.svg",metadata={"Date":None},**crop)
    fig.savefig(out/"Panel_e.pdf",metadata={"CreationDate":None,"ModDate":None},**crop)
    fig.savefig(out/"Panel_e.png",**crop)
    plt.close(fig)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=HERE/"rendered")
    parser.add_argument("--rsvg",default=shutil.which("rsvg-convert"),help="Path to rsvg-convert for SVG to PDF")
    parser.add_argument("--preview",action="store_true")
    opt=parser.parse_args()
    export(opt.out,opt.rsvg,opt.preview)
