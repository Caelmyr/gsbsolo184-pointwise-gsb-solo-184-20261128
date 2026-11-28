"""Procedural transfer cards with a pair of unlabeled guide holes."""
from datetime import datetime,timedelta,timezone

import numpy as np
from PIL import Image,ImageDraw

from .frame import Frame,Scene

WIDTH,HEIGHT=466,288
TRAINING_SOURCE="transferfolio-material-cards-t8-v1"
TRAINING_LABEL="T-8 · Transfer card witnesses"


def sampled_card(index):
    y,x=np.indices((HEIGHT,WIDTH))
    plate=np.full((HEIGHT,WIDTH,3),[62,59,62],dtype=float)
    bed=(x>=41)&(x<=421)&(y>=39)&(y<=248)
    film=(x>=95)&(x<=373)&(y>=75)&(y<=227)
    plate[bed]=[181,173,175]
    shade=np.cos(x/11)*2.8+np.sin((x+y)/17)*3.7+2*np.sin(y/12)
    plate[bed]+=shade[bed,None]
    plate[film]=[214,201,205]
    plate[film]+=shade[film,None]
    for ax in (145,325):
        well=(x-ax)**2+(y-155)**2<=10**2
        plate[well]=[44,46,47]
    # Each frame keeps the same fixed red and blue detector sites and carries one
    # mark of each colour; the empty partner site is measured plain stock, not a
    # missing mark. The sites lie on the card's symmetry axes, so several hole
    # isometries remain geometrically admissible. That ambiguity is reported
    # honestly as "pending-evidence" rather than forcing a single orientation;
    # general-position sites (covered by the unit tests) separate all four.
    red_xy=((235,107),(235,203),(235,203),(235,107))
    blue_xy=((262,155),(262,155),(208,155),(262,155))
    rx,ry=red_xy[index]
    bx,by=blue_xy[index]
    plate[(x-rx)**2+(y-ry)**2<=6**2]=[206,56,54]
    plate[(x-bx)**2+(y-by)**2<=6**2]=[62,91,208]
    scuff=(x-110)**2+(y-189)**2<64
    plate[scuff]=[65,59,62]
    for px,color in ((72,[53,107,153]),(391,[169,101,74]),(408,[98,144,121])):
        plate[(abs(x-px)<8)&(y>=54)&(y<=64)]=color
    image=Image.fromarray(np.rint(plate.clip(0,255)).astype(np.uint8))
    labels=ImageDraw.Draw(image)
    labels.text((77,52),"T-8 / TWO-HOLE TRANSFER CARD",fill=(68,55,64))
    labels.text((114,230),"MATERIAL WITNESSES   /   GUIDE AXIS",fill=(69,61,66))
    return np.asarray(image)


def survey_frames():
    acquired=datetime(2026,11,28,9,0,tzinfo=timezone.utc)
    names=("T-8 · Original card","T-8 · Readable face","T-8 · Transfer face","T-8 · Film reference")
    shots=[]
    for i,name in enumerate(names):
        valid=np.ones((HEIGHT,WIDTH),dtype=bool)
        if i in (1,2):
            valid[231:235,58+i*15:67+i*15]=False
        meta=Scene.read({"name":name,"captured_at":(acquired+timedelta(minutes=i*5)).isoformat(),
            "orientation":"upright","light_mode":"reflected","instrument":"T-8 transfer evidence camera",
            "specimen_kind":"transfer-original" if i==0 else "transfer-proof" if i<3 else "film-reference",
            "specimen_part":"datum-field","mm_per_pixel":.025,
            "notes":"Procedural example. The two physical guide holes are unnumbered."},synthetic=True)
        shots.append(Frame(sampled_card(i),valid,meta))
    return shots
