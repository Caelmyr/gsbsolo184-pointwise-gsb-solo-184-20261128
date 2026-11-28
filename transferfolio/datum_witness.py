"""Measure the old unsigned datum geometry and native stock marks on transfer cards.

The two guide holes have no left/right identity, so every geometric comparison
enumerates the full set of plane isometries that map the original hole pair onto
an observed pair as an unordered set: orientation preserving (direct) and
orientation reversing (reflected) motions, each with both hole pairings. The
ledger freezes every physical candidate and records the single chosen use; the
use selects an orientation class but never deletes the other class from the
physical record.
"""
import numpy as np

from .colour import luminance_from_frame
from .cover import share
from . import isometry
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


def frozen_hole_isometries(holes):
    """All four physical hole-pair isometries, with neither class removed."""
    return isometry.candidate_isometries(holes)


def datum_ledger(frame,options):
    area=box_for(frame,options)
    holes,tags=mark_sites(frame,area,options)
    ceiling=value_range(options.get("hole_ceiling",.18),"Maximum true hole light",0.,1.)
    gap=integer(options.get("channel_gap",42),"Minimum color mark channel gap",1,240)
    intended_use=isometry.checked_use(options.get("intended_use",isometry.ARCHIVE_USE))
    anchor,known,marks=inspect(frame,holes,tags,ceiling,gap)
    outline,coverage,planes=frame_planes(frame,area,holes+[p for v in tags.values() for p in v])
    span=float(np.linalg.norm(np.asarray(holes[0])-holes[1]))
    candidates=frozen_hole_isometries(holes)
    class_counts={name:sum(row["orientation_class"]==name for row in candidates)
                  for name in isometry.ORIENTATION_CLASSES}
    return {
        "title":"Transfer datum ledger","annotation":outline,"original_holes":anchor,"material_marks":marks,
        "hole_isometries":candidates,
        "statistics":{**coverage,"original_dark_holes":known,"datum_spacing_px":rounded(span,8),
                      "original_material_marks":sum(row["detected_xy"] is not None for row in marks),
                      "hole_isometry_candidates":len(candidates),
                      "direct_candidates":class_counts[isometry.DIRECT],
                      "reflected_candidates":class_counts[isometry.REVERSED]},
        "saved_use":{"intended_use":intended_use,
                     "allowed_orientation_class":isometry.USE_CLASSES[intended_use],
                     "description":isometry.USE_LABELS[intended_use],
                     "physical_classes_retained":list(isometry.ORIENTATION_CLASSES)},
        "guidance":{"bounds_xyxy":area,"grid":list(frame.shape),"orientation":frame.metadata.orientation,
            "scale_mm":frame.metadata.mm_per_pixel,"holes":holes,"material_sites":tags,
            "hole_ceiling":ceiling,"channel_gap":gap,"intended_use":intended_use,
            "hole_isometries":candidates},
        "legend":"Registers two unnumbered dark guide holes as an unordered pair and freezes every "
                 "direct and reflected hole isometry; the saved use selects one class without deleting the other.",
    },planes


def _site_lookup(frame,tags,gap):
    light,_=luminance_from_frame(frame)
    table={}
    for role,points in tags.items():
        for x,y in points:
            reading=native_marker(frame,light,x,y,gap)
            table[(x,y)]={"role":role,"reading":reading}
    return table


def _nearest_role_site(predicted,role_table):
    """Nearest saved test site of one role to a predicted detector position."""
    target=np.asarray(predicted,dtype=np.float64)
    best=None
    for (x,y),entry in role_table.items():
        distance=float(np.linalg.norm(target-np.array([x,y],dtype=np.float64)))
        if best is None or distance<best["distance_px"]:
            reading=entry["reading"]
            best={"site_xy":[x,y],"role":entry["role"],"distance_px":rounded(distance,8),
                  "measured":bool(reading["original"]),"observed_role":reading["role"],
                  "linear_light":reading["linear_light"],"rgb":reading["rgb"]}
    return best


def _site_verdict(nearest,role,tolerance):
    """Classify one transformed original site against its role's nearest site."""
    if nearest is None or nearest["distance_px"]>tolerance:
        return "no-saved-site-within-tolerance"
    if not nearest["measured"]:
        # A missing original is recorded as an absence reason, never an absent mark.
        return "original-site-unmeasured"
    if nearest["observed_role"]==role:
        return "mark-supports"
    if nearest["observed_role"]=="plain":
        return "original-mark-absent"
    return "different-mark-contradicts"


def _role_evidence(matrix,role,original_sites,source_table,current_table,tolerance):
    """Bidirectional mark test for one material role under one isometry.

    Forward direction: every original site that carried this role's mark must
    transform onto a site that still carries the same mark. Reverse direction:
    every mark of this role measured in the witness must be the image of an
    originally marked site. Plain or unmeasured sites are absences and do not
    constrain the motion.
    """
    role_source={(x,y):entry for (x,y),entry in source_table.items() if entry["role"]==role}
    role_current={(x,y):entry for (x,y),entry in current_table.items() if entry["role"]==role}
    forward=[]
    for (x,y),entry in role_source.items():
        if entry["reading"]["role"]!=role:
            continue
        predicted=isometry.apply(matrix,[[x,y]])[0]
        nearest=_nearest_role_site(predicted,role_current)
        verdict=_site_verdict(nearest,role,tolerance)
        forward.append({"original_site_xy":[x,y],"predicted_xy":np.rint(predicted).astype(int).tolist(),
                        "nearest_saved_site":nearest,"verdict":verdict})
    inverse=np.linalg.inv(matrix)
    reverse=[]
    for (x,y),entry in role_current.items():
        if entry["reading"]["role"]!=role:
            continue
        back=isometry.apply(inverse,[[x,y]])[0]
        nearest=_nearest_role_site(back,role_source)
        verdict=_site_verdict(nearest,role,tolerance)
        reverse.append({"witness_site_xy":[x,y],"back_projected_xy":np.rint(back).astype(int).tolist(),
                        "nearest_original_site":nearest,"verdict":verdict})
    checks=forward+reverse
    contradictions=[row for row in checks if row["verdict"] in
                    ("different-mark-contradicts","no-saved-site-within-tolerance")]
    supports=[row for row in checks if row["verdict"]=="mark-supports"]
    if contradictions:
        status="contradicts"
    elif supports:
        status="supports"
    else:
        status="original-mark-absent"
    return {"mark":role,"status":status,
            "forward_mark_checks":forward,"reverse_mark_checks":reverse,
            "support_check_count":len(supports),
            "contradiction_check_count":len(contradictions),
            "plain_absent_site_count":sum(row["verdict"]=="original-mark-absent" for row in checks),
            "unmeasured_site_count":sum(row["verdict"]=="original-site-unmeasured" for row in checks)}


def _absence_reasons(site_table):
    """Every saved test site without its role's mark, with the native reason."""
    rows=[]
    for (x,y),entry in sorted(site_table.items()):
        reading=entry["reading"]
        if reading["original"] and reading["role"]==entry["role"]:
            continue
        if not reading["original"]:
            reason="original site unmeasured (no detector support)"
        elif reading["role"]=="plain":
            reason="original site measured plain stock, no material mark"
        else:
            reason=f"original site holds the {reading['role']} mark instead"
        rows.append({"mark":entry["role"],"site_xy":[x,y],"measured":bool(reading["original"]),
                     "observed_role":reading["role"],"reason":reason,
                     "linear_light":reading["linear_light"],"rgb":reading["rgb"]})
    return rows


def evaluate_isometries(original_holes,observed_holes,tags,source,current,gap,tolerance,known_holes):
    source_table=_site_lookup(source,tags,gap)
    current_table=_site_lookup(current,tags,gap)
    candidates=isometry.candidate_isometries(original_holes,observed_holes)
    physical_holes=known_holes==2
    for row in candidates:
        matrix=isometry.matrix_of(row)
        role_rows=[_role_evidence(matrix,role,tags[role],source_table,current_table,tolerance)
                   for role in ("red","blue")]
        statuses={row_["mark"]:row_["status"] for row_ in role_rows}
        geometric_fit=row["hole_residual_max_px"]<=tolerance
        hole_ok=geometric_fit and physical_holes
        contradicted=any(value=="contradicts" for value in statuses.values())
        supported=any(value=="supports" for value in statuses.values())
        row["geometric_hole_fit"]=bool(geometric_fit)
        row["dark_holes_confirmed"]=bool(physical_holes)
        row["hole_fit"]=bool(hole_ok)
        row["material_roles"]=role_rows
        row["material_supported"]=supported
        row["eligible"]=bool(hole_ok and not contradicted and supported)
        if not physical_holes:
            row["exclusion"]="the two original holes were not both read as dark guide holes"
        elif not geometric_fit:
            row["exclusion"]="holes do not fit within tolerance"
        elif contradicted:
            row["exclusion"]="a measured mark contradicts the predicted saved site"
        elif not supported:
            row["exclusion"]="no measured mark reaches a predicted saved site; absence is recorded separately"
        else:
            row["exclusion"]=None
    return candidates,_absence_reasons(current_table)


def review_outcome(candidates,intended_use):
    eligible=[row for row in candidates if row["eligible"]]
    allowed_class=isometry.USE_CLASSES[intended_use]
    classes={row["orientation_class"] for row in eligible}
    if not eligible:
        outcome=isometry.OUTCOME_CONFLICT
        reason="No common hole isometry explains both measured material marks at the saved test sites."
    elif classes==set(isometry.ORIENTATION_CLASSES):
        outcome=isometry.OUTCOME_PENDING
        reason="Both direct and reflected isometries survive; the physical orientation is not yet decided."
    elif allowed_class not in classes:
        outcome=isometry.OUTCOME_MISMATCH
        reason=f"Every surviving isometry is {next(iter(classes))}, but the saved use ({intended_use}) " \
               f"requires {allowed_class} motions."
    else:
        outcome=isometry.OUTCOME_VERIFY
        reason=f"Every surviving isometry belongs to the {allowed_class} class required by the saved use."
    return outcome,reason,allowed_class,eligible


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
    tolerance=value_range(options.get("hole_tolerance_px",1.),"Hole and mark fit tolerance (px)",0.05,30)
    intended_use=isometry.checked_use(saved.get("intended_use",isometry.ARCHIVE_USE))
    current_holes,current_tags=mark_sites(current,area,saved)
    _,_,original=inspect(source,holes,tags,ceiling,gap)
    anchor,known,marks=inspect(current,current_holes,tags,ceiling,gap)
    spacing_ok,spacing_delta=isometry.spacing_match(holes,current_holes,tolerance)
    candidates,absence=evaluate_isometries(holes,current_holes,tags,source,current,gap,tolerance,known)
    outcome,reason,allowed_class,eligible=review_outcome(candidates,intended_use)
    outline,coverage,planes=frame_planes(current,area,current_holes+[p for v in tags.values() for p in v])
    rows=[]
    for first,second in zip(original,marks,strict=True):
        old,new=first["radius_px"],second["radius_px"]
        shift=rounded(abs(new-old),8) if new is not None and old is not None else None
        rows.append({**second,"original_source_radius_px":old,"absolute_radius_difference_px":shift})
    best_residual=min((row["hole_residual_max_px"] for row in candidates),default=None)
    return {
        "title":"Transfer mark review","annotation":outline,"original_holes":anchor,"material_marks":rows,
        "hole_isometry_review":candidates,
        "original_mark_absences":absence,
        "isometry_verdict":{"outcome":outcome,"reason":reason,"saved_intended_use":intended_use,
                           "allowed_orientation_class":allowed_class,
                           "eligible_candidates":[row["candidate"] for row in eligible],
                           "eligible_classes":sorted({row["orientation_class"] for row in eligible}),
                           "hole_spacing_delta_px":spacing_delta,"hole_spacing_matches":bool(spacing_ok),
                           "fit_tolerance_px":tolerance},
        "statistics":{**coverage,"same_original_holes":known,
                        "red_radius_difference_px":rows[0]["absolute_radius_difference_px"],
                        "blue_radius_difference_px":rows[1]["absolute_radius_difference_px"],
                        "hole_fit_offset_px":best_residual if known==2 else None,
                        "hole_spacing_delta_px":spacing_delta,
                        "physical_hole_isometries":len(candidates),
                        "eligible_hole_isometries":len(eligible),
                        "direct_eligible":sum(row["orientation_class"]==isometry.DIRECT and row["eligible"] for row in candidates),
                        "reflected_eligible":sum(row["orientation_class"]==isometry.REVERSED and row["eligible"] for row in candidates),
                        "isometry_outcome":outcome},
        "decision":{"usable":outcome==isometry.OUTCOME_VERIFY,"reason":reason},
        "legend":"Tests every direct and reflected isometry of the unordered hole pair against the fixed red "
                 "and blue test sites; missing original sites are recorded as absences, not absent marks.",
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
