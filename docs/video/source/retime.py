import json, numpy as np, re
seg=json.load(open('voice/segments.json'))
seg[4]=[23.40,27.01]; seg[5]=[27.32,30.61]
vd=[b-a for a,b in seg]
# old subtitle intervals (from intro2.html SUBS)
h=open('intro2.html').read()
subs=[(float(a),float(b)) for a,b in re.findall(r"^\[([\d.]+),([\d.]+),'",h,re.M)]
assert len(subs)==25,len(subs)
knots=[(0.0,0.0)]
# title: hold at old 2.4
title_new=0.5+vd[0]+0.45
knots+= [(2.4,2.4),(2.4+title_new-4.6,2.4),(title_new,4.6)]
voice_at=[0.5]
n=title_new; o=4.6
for i,(a,b) in enumerate(subs):
    if a>o: n+= a-o; o=a; knots.append((n,o))   # gap 1:1
    if b>900: b=a+3.6
    Lold=b-a; Lnew=max(Lold, vd[i+1]+0.65)
    if i==24: Lnew=max(Lnew,3.6)+1.6
    r=min(Lnew/Lold,1.3); lin=(Lold-0.3)*r; hold=Lnew-lin-0.3
    voice_at.append(n+0.2)
    knots+= [(n+lin,b-0.3),(n+lin+hold,b-0.3),(n+Lnew,b)]
    n+=Lnew; o=b
total=n
json.dump({'knots':knots,'voice_at':voice_at,'total':total,'seg':seg},open('voice/warp.json','w'))
print('total',round(total,2))
for i,(a,b) in enumerate(subs[:6]): print(i, a,b)
