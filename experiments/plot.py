"""Group the historical QA counts without fitting a model."""
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
import csv

def chart(target):
    with open('results/question_type_results.csv') as f:
        rows=list(csv.DictReader(f))
    img=Image.new('RGB',(1200,520),'white')
    draw=ImageDraw.Draw(img)
    def label(x,y,text,size,color='#172e40'):
        draw.text((x,y),text,font=ImageFont.load_default(size),fill=color)
    label(46,24,'Where did the 85 additional correct answers come from?',36)
    label(46,84,'Historical held-out questions   /   48 families   /   same color and depth features',23)
    for i,(title,match) in enumerate([('Category counts (Q7)',True),('Other questions',False)]):
        y=150+i*165
        label(46,y,title,26)
        for j,(key,name,color) in enumerate([('U','Uniform','#64788b'),('B2','Calibrated','#007b71')]):
            group=[r for r in rows if r['key']==key and (r['task']=='Q7')==match]
            a,n=[sum(int(r[k]) for r in group) for k in ('correct','total')]
            t=y+48+j*45
            label(46,t,name,23)
            draw.rectangle((225,t,895,t+25),fill='#eaf0f3')
            draw.rectangle((225,t,225+round(670*a/n),t+25),fill=color)
            label(918,t,f'{a}/{n}   {a/n:.2%}',22)
    label(46,477,'Bars start at zero and end at 100%. The task breakdown is exploratory.',20)
    img.save(target)

if __name__=='__main__':
    chart(Path('results/counting.png'))
