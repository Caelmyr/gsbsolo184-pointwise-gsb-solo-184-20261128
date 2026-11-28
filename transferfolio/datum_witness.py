"""Measure the old unsigned datum geometry and native stock marks on transfer cards."""
import numpy as np

from .colour import luminance_from_frame
from .cover import share
from .spatial import image_points,rectangle
from .values import InputError,integer,mapping,rounded,sequence,value_range


def box_for(frame,options):
    height,width=frame.shape
    ys,xs=rectangle(options.get("points") or [[width*.17,height*.18],[width*.84,height*.81]],frame.shape)
    return [int(xs.start),int(ys.start),int(xs.stop)-1,int(ys.stop)-1]


def box_members(shape,bounds):
    left,top,right,bottom=bounds
    mask=np.zeros(shape,dtype=bool)
    mask[top:bottom+1,left:right+1]=True
    return mask,[[left,top],[right,top],[right,bottom],[left,bottom]]


def checked_box(frame,raw):
    left,top,right,bottom=sequence(raw,"Saved transfer field",4,4)
    height,width=frame.shape
    left=integer(left,"Original left",0,width-1)
    top=integer(top,"Original top",0,height-1)
    right=integer(right,"Original right",left,width-1)
    bottom=integer(bottom,"Original bottom",top,height-1)
    return [left,top,right,bottom]


def same_grid(current,source):
    if current.shape!=source.shape or current.metadata.orientation!=source.metadata.orientation:
        raise InputError("Use transfer-card photos on the original fixed detector grid.")
    if abs(current.metadata.mm_per_pixel/source.metadata.mm_per_pixel-1)>.005:
        raise InputError("Use the pixel spacing recorded with the original transfer card.")


def checked_sites(frame,points,bounds,name):
    left,top,right,bottom=bounds
    source=np.rint(image_points(points,frame.shape,name,2,2)).astype(int).tolist()
    if source[0]==source[1] or any(not left<=x<=right or not top<=y<=bottom for x,y in source):
        raise InputError("Mark the two distinct original pixels inside the transfer field.")
    return source


def mark_sites(frame,bounds,options):
    left,top,right,bottom=bounds
    width,height=right-left,bottom-top
    xc,yc=left+width*.5,top+height*.53
    sample_holes=[[left+width*.27,yc],[left+width*.73,yc]]
    sample={"red":[[xc,top+height*.28],[xc,top+height*.78]],
            "blue":[[left+width*.40,yc],[left+width*.60,yc]]}
    holes=checked_sites(frame,options.get("holes") or sample_holes,bounds,"Unnumbered original holes")
    named=mapping(options.get("material_sites") or sample,"Native material witness sites")
    if set(named)!={"red","blue"}:
        raise InputError("Specify two detector sites for each original material mark.")
    tags={role:checked_sites(frame,named[role],bounds,"Original "+role+" mark sites") for role in ("red","blue")}
    sites=holes+[pt for role in tags.values() for pt in role]
    if len({tuple(p) for p in sites})!=len(sites):
        raise InputError("A detector pixel cannot serve two distinct datum roles.")
    return holes,tags


def native_marker(frame,light,x,y,gap):
    if not frame.valid[y,x]:
        return {"x":x,"y":y,"original":False,"role":None,"linear_light":None,"rgb":None}
    r,g,b=map(int,frame.rgb[y,x])
    role="red" if r-max(g,b)>=gap else "blue" if b-max(r,g)>=gap else "plain"
    return {"x":x,"y":y,"original":True,"role":role,"linear_light":float(light[y,x]),"rgb":[r,g,b]}


def inspect(frame,holes,tags,ceiling,gap):
    light,_=luminance_from_frame(frame)
    registered=[native_marker(frame,light,x,y,gap) for x,y in holes]
    known=sum(p["original"] and p["linear_light"]<=ceiling for p in registered)
    center=np.asarray(holes).mean(axis=0)
    records=[]
    for role,points in tags.items():
        candidates=[native_marker(frame,light,x,y,gap) for x,y in points]
        measured=[p for p in candidates if p["role"]==role]
        winner=measured[0] if len(measured)==1 else None
        radius=float(np.linalg.norm(np.asarray([winner["x"],winner["y"]])-center)) if winner is not None else None
        records.append({"mark":role,"original_candidates":candidates,
                        "detected_xy":[winner["x"],winner["y"]] if winner is not None else None,
                        "radius_px":rounded(radius,8) if radius is not None else None,
                        "original_site_count":sum(p["original"] for p in candidates)})
    return registered,known,records


def frame_planes(frame,bounds,sites):
    scope,outline=box_members(frame.shape,bounds)
    light,valid=luminance_from_frame(frame)
    actual=scope&valid
    picks=np.zeros(frame.shape,dtype=bool)
    for x,y in sites:
        picks[y,x]=valid[y,x]
    return outline,{"window_pixels":int(scope.sum()),"observed_pixels":int(actual.sum()),
                    "original_coverage":share(actual.sum(),scope.sum())}, {
        "main":np.where(actual,light,np.nan),"support":actual,"selection":picks,"uncertain":scope&~valid}


def datum_ledger(frame,options):
    area=box_for(frame,options)
    holes,tags=mark_sites(frame,area,options)
    ceiling=value_range(options.get("hole_ceiling",.18),"Maximum true hole light",0.,1.)
    gap=integer(options.get("channel_gap",42),"Minimum color mark channel gap",1,240)
    anchor,known,marks=inspect(frame,holes,tags,ceiling,gap)
    outline,coverage,planes=frame_planes(frame,area,holes+[p for v in tags.values() for p in v])
    span=float(np.linalg.norm(np.asarray(holes[0])-holes[1]))
    return {
        "title":"Transfer datum ledger","annotation":outline,"original_holes":anchor,"material_marks":marks,
        "statistics":{**coverage,"original_dark_holes":known,"datum_spacing_px":rounded(span,8),
                      "original_material_marks":sum(row["detected_xy"] is not None for row in marks)},
        "guidance":{"bounds_xyxy":area,"grid":list(frame.shape),"orientation":frame.metadata.orientation,
            "scale_mm":frame.metadata.mm_per_pixel,"holes":holes,"material_sites":tags,
            "hole_ceiling":ceiling,"channel_gap":gap},
        "legend":"Registers two unnumbered dark guide holes and actual native red and blue material marks.",
    },planes


def transfer_review(current,source,options):
    same_grid(current,source)
    guide=options.get("datum_finding")
    area=box_for(source,options) if guide is None else checked_box(source,guide.get("bounds_xyxy"))
    if guide is not None and (guide.get("grid")!=list(source.shape) or guide.get("orientation")!=source.metadata.orientation):
        raise InputError("Use the exact raster of the saved transfer datum.")
    saved=guide or options
    holes,tags=mark_sites(source,area,saved)
    ceiling=value_range(saved.get("hole_ceiling",.18),"Saved maximum hole light",0.,1.)
    gap=integer(saved.get("channel_gap",42),"Saved color mark channel gap",1,240)
    _,_,original=inspect(source,holes,tags,ceiling,gap)
    anchor,known,marks=inspect(current,holes,tags,ceiling,gap)
    outline,coverage,planes=frame_planes(current,area,holes+[p for v in tags.values() for p in v])
    rows=[]
    for first,second in zip(original,marks,strict=True):
        old,new=first["radius_px"],second["radius_px"]
        shift=rounded(abs(new-old),8) if new is not None and old is not None else None
        rows.append({**second,"original_source_radius_px":old,"absolute_radius_difference_px":shift})
    return {
        "title":"Transfer mark review","annotation":outline,"original_holes":anchor,"material_marks":rows,
        "statistics":{**coverage,"same_original_holes":known,
                        "red_radius_difference_px":rows[0]["absolute_radius_difference_px"],
                        "blue_radius_difference_px":rows[1]["absolute_radius_difference_px"],
                        "hole_fit_offset_px":0 if known==2 else None},
        "legend":"Compares both fixed holes and unsigned mark radii. Raw material evidence remains individually visible.",
    },planes


def native_mark_row(frame,options):
    bounds=box_for(frame,options)
    left,top,right,bottom=bounds
    y=integer(options.get("row",int(round((top+bottom)/2))),"Original mark row",top,bottom)
    gap=integer(options.get("channel_gap",42),"Minimum marker channel separation",1,240)
    light,_=luminance_from_frame(frame)
    marks=[native_marker(frame,light,x,y,gap) for x in range(left,right+1)]
    outline,coverage,planes=frame_planes(frame,[left,y,right,y],[(x,y) for x in range(left,right+1)])
    return {"title":"Native datum row","annotation":outline,"profile":marks,"statistics":coverage,
        "legend":"Reads actual detector color and support in a single fixed original row."},planes
