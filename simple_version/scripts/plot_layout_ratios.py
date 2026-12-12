"""Rebuild the blog comparison as SVG; no third-party dependencies."""
from pathlib import Path
from collections import defaultdict
import csv
from html import escape
ROOT = Path(__file__).resolve().parents[1]
timings = defaultdict(list)
with (ROOT / 'bench_results.csv').open() as f:
    for row in csv.DictReader(f):
        timings[row['variant'], int(row['size'])].append(float(row['ms']))
means = {k: sum(v)/len(v) for k,v in timings.items()}
sizes = [64, 256, 512, 1000, 1024, 2000, 2048]
svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 460" role="img" aria-labelledby="title desc">',
'<title id="title">Loop order versus storage layout</title>',
'<desc id="desc">Two bar charts compare speed ratios at selected matrix sizes. The dashed line marks equal speed.</desc>',
'<rect width="1100" height="460" fill="white"/>',
'<style>text{font-family:Arial,sans-serif;fill:#222;font-size:13px}.title{font-size:19px;font-weight:bold}.small{font-size:11px}</style>']
def text(x,y,s,cls='',anchor='start'):
    svg.append(f'<text x="{x}" y="{y}" class="{cls}" text-anchor="{anchor}">{escape(s)}</text>')
for panel,(title,subtitle,series,limit) in enumerate([
 ('Changing loop order','i-k-j speed ÷ i-j-k speed', [('Flat array','ikj_flat','ijk_flat','#2563eb'),('Vector of vectors','ikj_normal','ijk_normal','#d97706')],7),
 ('Changing storage layout','Flat speed ÷ vector-of-vectors speed', [('i-k-j','ikj_flat','ikj_normal','#2563eb'),('i-j-k','ijk_flat','ijk_normal','#d97706')],4.5)]):
    left=55+panel*550; top=115; bottom=345; width=480
    text(left,28,title,'title');text(left,51,subtitle)
    for j,(label,_,_,color) in enumerate(series):
        xx=left+j*185
        svg.append(f'<rect x="{xx}" y="72" width="12" height="12" fill="{color}"/>')
        text(xx+18,83,label)
    for tick in range(int(limit)+1):
        y=bottom-tick/limit*(bottom-top)
        svg.append(f'<path d="M{left},{y}h{width}" stroke="#e5e7eb"/>')
        text(left-8,y+4,f'{tick}×',anchor='end')
    for i,n in enumerate(sizes):
        center=left+(i+.5)*width/len(sizes)
        text(center,bottom+22,f'{n:,}','small','middle')
        for j,(_,num,den,color) in enumerate(series):
            ratio=means[den,n]/means[num,n]; h=ratio/limit*(bottom-top)
            xx=center-25+j*26
            svg.append(f'<rect x="{xx}" y="{bottom-h}" width="23" height="{h}" fill="{color}"/>')
            text(xx+11.5,bottom-h-7,f'{ratio:.1f}×','small','middle')
    y=bottom-(bottom-top)/limit
    svg.append(f'<path d="M{left},{y}h{width}" stroke="#333" stroke-dasharray="5 4"/>')
    text(left+width/2,390,'Matrix size n',anchor='middle')
text(550,422,'Dashed line = same speed. Above 1× favors i-k-j (left) or flat storage (right).',anchor='middle')
text(550,445,'Selected sizes; ratios use mean execution times across three seeds.','small','middle')
svg.append('</svg>')
(ROOT/'blog_figures/02_loop_order_and_layout_ratios.svg').write_text('\n'.join(svg))
