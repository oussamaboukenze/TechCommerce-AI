from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
import pandas as pd,numpy as np,json
R=Path('reports/classification')
F=R/'figures'
F.mkdir(exist_ok=True)
navy='#142e49'
teal='#007d78'
orange='#bc531d'
blue='#3767ac'
grey='#546b7b'
colors=[teal,blue,orange,'#714295','#596779']
def txt(x,y,s,n=24,c=navy,b=False,anchor='lm'):
    font=ImageFont.truetype('arialbd.ttf' if b else 'arial.ttf',n)
    d.text((x,y),str(s),font=font,fill=c,anchor=anchor)
def start(title,subtitle,h=850,w=1500):
    global im,d
    im=Image.new('RGB',(w,h),'white')
    d=ImageDraw.Draw(im)
    d.rectangle((0,0,w,10),fill=teal)
    txt(55,64,title,38,b=True)
    txt(55,116,subtitle,24,grey)
def save(name):
    im.save(F/(name+'.png'),dpi=(160,160))
def bars(title,sub,labels,values,name,fmt='.3f',left=390):
    start(title,sub,200+74*len(labels))
    for i,(label,v) in enumerate(zip(labels,values)):
        y=180+74*i
        txt(55,y,label,22)
        end=left+int((1270-left)*v/max(values))
        d.rounded_rectangle((left,y-17,end,y+17),5,fill=teal if v==max(values) else blue)
        txt(end+18,y,format(v,fmt),23,b=True)
    save(name)
counts=pd.read_csv(R/'strates.csv',index_col=0).sum()
dist=pd.DataFrame(dict(n=counts,pct=100*counts/counts.sum()))
dist.to_csv(R/'distribution.csv',index_label='rating')
bars('Une majorité de notes cinq étoiles','199 985 avis nettoyés  /  Toutes les partitions',
    [f'{i} étoile(s)   ·   {dist.pct[i]:.2f} %' for i in counts.index],counts,'distribution',',d')
names=['Dummy','Initial','Arbre','Foret','MLP']
pretty=['Majoritaire','Arbre initial','Arbre optimisé','Forêt optimisée','MLP optimisé']
methods=['Sans correction','Pondération','Suréchantillonnage','Sous-échantillonnage']
a=pd.read_csv(R/'cv_Arbre.csv').iloc[:4]
bars('Effet de l’équilibrage à arbre constant','Validation croisée  /  F1 macro moyen  /  Même profondeur et mêmes variables enrichies',
    methods,a.mean_test_f1_macro,'equilibrage')
for key,subtitle in [('validation','Validation croisée · moyennes sur cinq folds'),('test','Test final · 39 997 avis')]:
    t=pd.read_csv(R/f'{key}.csv').set_index('model').loc[names]
    start('Comparaison des modèles',subtitle)
    for j,label in enumerate(['F1 macro','Rappel macro','Précision macro','Accuracy','F1 pondéré']):
        txt(402+j*225,185,label,23,b=True,anchor='mm')
    for i,name in enumerate(pretty):
        y=263+i*112
        txt(52,y,name,25,b=True)
        for j,k in enumerate(['f1_macro','recall_macro','precision_macro','accuracy','f1_weighted']):
            x=402+j*225
            v=t.iloc[i][k]
            d.rounded_rectangle((x-101,y-42,x+101,y+42),8,fill=teal if v==t[k].max() else '#e9f1f6')
            txt(x,y,f'{v:.3f}',29,'white' if v==t[k].max() else navy,True,'mm')
    save(key)
    reports=json.loads((R/('cv_reports.json' if key=='validation' else 'test_reports.json')).read_text())
    start('Matrices de confusion',subtitle+'  /  Lignes = notes réelles   ·   Colonnes = prédictions   ·   Couleur = proportion de la ligne',1150,1740)
    for k,name in enumerate(names):
        x=95+565*(k%3)
        y=265+485*(k//3)
        txt(x,y-80,pretty[k],27,b=True)
        cm=np.array(reports[name]['matrix'])
        for i in range(5):
            txt(x-24,y+34+i*68,i+1,21,grey,True,'mm')
            txt(x+45+i*90,y-24,i+1,21,grey,True,'mm')
            for j in range(5):
                v=cm[i,j]/cm[i].sum()
                u=x+j*90
                w=y+i*68
                d.rectangle((u,w,u+87,w+65),fill=tuple(int(a*(1-v)+b*v) for a,b in zip((238,245,249),(0,88,100))))
                txt(u+44,w+33,cm[i,j],22,'white' if v>.58 else navy,True,'mm')
    save('matrices_'+key)
for k in ['fit_s','pred_s']:
    bars('Temps d’entraînement' if k=='fit_s' else 'Temps de prédiction','Secondes  /  Prétraitement inclus  /  Protocole final',pretty,t[k],k,'.4f')
for name in ['Initial','Arbre','Foret']:
    df=pd.read_csv(R/f'importance_{name}.csv').head(12)
    bars('Importance des variables · '+pretty[names.index(name)],'Réduction moyenne d’impureté  /  Les associations ne démontrent pas une causalité',
        [s.split('__')[-1][:38] for s in df.feature],df.importance,'importance_'+name,'.4f',550)
start('Courbes d’apprentissage','F1 macro moyen sur 5 folds   /   Bleu = entraînement   ·   Orange = validation   /   Fraction des groupes disponibles',1100)
for i,name in enumerate(names[1:]):
    df=pd.read_csv(R/f'curve_{name}.csv').groupby('fraction').mean(numeric_only=True)
    x=105+720*(i%2)
    y=525+455*(i//2)
    txt(x,y-338,pretty[i+1],26,b=True)
    for j in range(5):
        w=y-j*70
        txt(x-12,w,f'{j*.20:.2f}',18,grey,anchor='rm')
        d.line((x,w,x+570,w),fill='#cbdde7',width=2)
    for k,c in [('train',blue),('valid',orange)]:
        points=[(x+int(f*550),y-int(v*280/.80)) for f,v in df[k].items()]
        d.line(points,fill=c,width=5)
        for u,w in points:
            d.ellipse((u-7,w-7,u+7,w+7),fill=c)
    for f in df.index:
        txt(x+int(f*550),y+26,f'{100*f:.0f} %',20,anchor='mm')
save('apprentissage')

