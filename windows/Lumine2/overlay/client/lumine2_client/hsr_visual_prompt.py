"""HSR HUD heuristics in 1280x720 model coordinates."""
from pathlib import Path
import math

import cv2
import numpy as np


def contours(mask):
    return cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]


def has_prompt(frame):
    gray = cv2.cvtColor(frame[290:480, 680:980], cv2.COLOR_BGR2GRAY)
    # Keyboard prompts use a dark circular keycap and a dark label to its right.
    for c in contours(cv2.inRange(gray, 0, 55)):
        x, y, w, h = cv2.boundingRect(c)
        if not (17 <= h <= 24 and .8*h <= w <= 1.2*h and cv2.contourArea(c) > .60*w*h):
            continue
        cap = cv2.resize(gray[y:y+h, x:x+w], (20, 20))
        label = gray[y+4:y+h-4, x+w+40:x+w+90]
        if (label.size and np.mean(label < 85) > .4
                and np.mean(cap[4:14,6:8] > 145) >= .5
                and np.mean(cap[3:5,8:13] > 145) >= .5
                and np.mean(cap[8:11,8:13] > 145) >= .4
                and np.mean(cap[11:15,10:14] < 110) > .75):
            return True
    return False


_CORNER = cv2.imread(str(Path(__file__).with_name("hsr_portal_corner.png")))
_PORTAL_CORNERS = [cv2.resize(_CORNER, None, fx=k, fy=k) for k in (.45,.6,.75,.9,1.05)]
# OpenCV builds the Lab conversion tables on first use.
cv2.cvtColor(np.zeros((1,1,3),np.uint8), cv2.COLOR_BGR2LAB)


def occluded_portal(pink, small):
    for c in contours(pink):
        x,y,w,h = cv2.boundingRect(c)
        if not (12 <= w <= 65 and 10 <= h <= 90 and 20 <= y <= 105 and 30 < x < 255):
            continue
        left, top = x-5, y-6
        patch = small[top:y+17,left:x+31]
        for corner in _PORTAL_CORNERS:
            score = cv2.matchTemplate(patch,corner,cv2.TM_CCOEFF_NORMED)
            _, confidence, _, (dx,dy) = cv2.minMaxLoc(score)
            height, width = corner.shape[:2]
            observed = patch[dy:dy+height, dx:dx+width]
            error = cv2.norm(observed, corner, cv2.NORM_L1)/observed.size
            if (confidence > .69 and error < 29) or (confidence > .65 and error < 23):
                scale = corner.shape[1]/23
                return (round(4*(left+dx+19*scale)),round(4*(top+dy+29*scale)))
    return None


def pink_portal(hsv, small, interact):
    # Fit the gold-bordered upright inset first. Its height sets the scale
    # for sampling both coloured door panels and the scene outside them.
    pink_mask = cv2.inRange(hsv, (135,45,95), (179,255,255))
    if cv2.countNonZero(pink_mask[20:125,30:265]) < 45:
        return None
    gold = cv2.inRange(hsv, (12, 65, 100), (37, 255, 255))
    gold[140:] = 0
    # A single vertical pixel column survives even on the distant door.
    vertical = cv2.morphologyEx(gold, cv2.MORPH_OPEN, np.ones((5,1),np.uint8))
    border = cv2.bitwise_and(gold, cv2.dilate(vertical, np.ones((3,11),np.uint8)))
    curves = list(cv2.findContours(gold if interact else border,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0])
    if interact or np.count_nonzero(cv2.inRange(hsv,(138,55,120),(175,200,245))) > 1000:
        dark = cv2.inRange(hsv,(0,0,0),(179,255,105))
        for curve in contours(dark):
            x,y,w,h = cv2.boundingRect(curve)
            if 45 < h <= 110 and .14*h <= w <= .32*h and x > 2:
                if np.mean(gold[y:y+h,x-2:x]) > 85:
                    curves.append(curve)
    for curve in curves:
        x, y, w, h = cv2.boundingRect(curve)
        cx, cy = x + w // 2, y + h // 2
        if not (12 <= h <= 110 and .14*h <= w <= .32*h and
                28 <= cy <= 122 and 0 <= cx-h and cx+h < 320):
            continue
        inner = hsv[y+h//5:y+4*h//5, x+w//3:x+w-w//3]
        if np.mean(inner[:,:,2] < 115) < .45:
            continue
        rows = slice(cy-h//4, cy+h//4)
        left = slice(x-h//4, x-1)
        right = slice(x+w+1, x+w+h//4)
        panels = np.concatenate((hsv[rows,left], hsv[rows,right]),axis=1)
        pink = cv2.inRange(panels,(135,40,75),(179,255,255))
        if np.mean(pink > 0) < .5:
            continue
        outer = hsv[rows,[cx-h,cx+h]]
        luminance = panels[:,:,2].mean() - outer[:,:,2].mean()
        saturation = panels[:,:,1].mean() - outer[:,:,1].mean()
        panel_color = small[rows,left].mean(axis=(0,1))
        surroundings = small[rows,[cx-h,cx+h]].mean(axis=(0,1))
        colors = np.uint8([[panel_color, surroundings]])
        lab = cv2.cvtColor(colors,cv2.COLOR_BGR2LAB).astype(float)
        chroma = np.linalg.norm(lab[0,0,1:] - lab[0,1,1:])
        if luminance > 5 or saturation > 12 or chroma > 12:
            return (4*cx,4*cy)
    return occluded_portal(pink_mask, small)


def visual_prompt(frame, mode="auto"):
    state = dict(has_interact_prompt=has_prompt(frame), target=None, source=None, confidence=0.)
    if mode == "off":
        return frame, state
    small = cv2.resize(frame, (320, 180))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    portal = pink_portal(hsv, small, state["has_interact_prompt"]) if mode in ("auto","portal","interact") else None
    state["portal_center"] = portal
    if state["has_interact_prompt"]:
        return frame, state
    value = hsv[:, :, 2]
    play = np.zeros(value.shape, np.uint8)
    play[24:136, 10:310] = 255
    play[:54, :54] = play[:35, 250:] = play[105:, 140:181] = 0
    play[45:, 274:] = play[125:, :75] = play[125:, 240:] = 0
    candidates = [(.95,"portal",*portal)] if portal else []
    if portal is None and mode in ("auto", "portal", "interact"):
        gold = cv2.inRange(hsv, (12, 80, 135), (35, 255, 255))
        for low, high in [((140,47,105),(175,210,245)), ((83,80,135),(138,255,255)),
                          ((12,80,135),(35,255,255))]:
            mask = cv2.inRange(hsv, low, high) & play
            if low[0] != 140:
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, None)
            for c in contours(mask):
                x,y,w,h = cv2.boundingRect(c)
                if not (12 <= w <= 100 and 1.08*w <= h <= 3*w and 30 <= y+h/2 <= 130):
                    continue
                fill = cv2.contourArea(c)/(w*h)
                core = value[y:y+h, x+w//3:x+2*w//3]
                trim = gold[y:y+h, x+w//4:x+3*w//4]
                sides = np.hstack((value[y:y+h,x-4:x], value[y:y+h,x+w:x+w+4]))
                contrast = value[y:y+h,x:x+w][mask[y:y+h,x:x+w]>0].mean()-sides.mean()
                # The door surrounds a dark upright inset with gold trim.
                dark_rows = np.mean(np.min(core,axis=1) < 100)
                gold_fraction = np.mean(trim > 0)
                # A sunlit pink door can be darker than the scenery beside it.
                saturation = hsv[:,:,1]
                flank_s = np.hstack((saturation[y:y+h,x-4:x], saturation[y:y+h,x+w:x+w+4]))
                sat_delta = saturation[y:y+h,x:x+w][mask[y:y+h,x:x+w]>0].mean() - flank_s.mean()
                pink_inset = low[0] == 140 and dark_rows > .6 and gold_fraction > .12 and sat_delta > 12
                if fill > .52 and dark_rows > .4 and gold_fraction > .012 and (contrast > 5 or pink_inset):
                    score = min(.99, .45+.20*fill+.20*dark_rows+contrast/400)
                    candidates.append((score,"portal",4*x+2*w,4*y+2*h))
    if mode in ("auto","enemy"):
        roi = frame[:210,:210]
        mh = cv2.cvtColor(roi,cv2.COLOR_BGR2HSV)
        dots = cv2.inRange(mh,(0,165,160),(8,255,255)) | cv2.inRange(mh,(173,165,160),(179,255,255))
        blips = []
        for c in contours(dots):
            _,_,w,h = cv2.boundingRect(c)
            m = cv2.moments(c)
            if 8 <= m["m00"] <= 120 and .65*w<=h<=1.5*w and m["m00"]>.44*w*h:
                blips.append((m["m10"]/m["m00"],m["m01"]/m["m00"]))
        if blips:
            edges = cv2.Canny(cv2.cvtColor(cv2.resize(roi,(105,105)),cv2.COLOR_BGR2GRAY),55,130)
            rings = cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]
            for ring in sorted(rings,key=cv2.contourArea,reverse=True):
                x,y,w,h = (2*n for n in cv2.boundingRect(ring))
                cx,cy = x+(w-1)/2,y+(h-1)/2
                if not (95 <= w <= 174 and .93*w <= h <= 1.07*w and
                        abs(cx-104)<15 and abs(cy-104)<15 and 4*cv2.contourArea(ring)>.68*w*h):
                    continue
                for bx,by in blips:
                    dx,dy = bx-cx,by-cy
                    if 5 < math.hypot(dx,dy) < w/2-5:
                        angle = math.degrees(math.atan2(dx,-dy))
                        candidates.append((1.,"minimap",round(640+550*angle/180),330))
                        state["bearing_deg"] = angle
                        break
                break
        warm = cv2.inRange(hsv,(0,165,185),(32,255,255)) & play
        warm[:28] = warm[105:] = 0
        for c in contours(warm):
            x,y,w,h = cv2.boundingRect(c)
            if not (4<=w<=22 and 3<=h<=15 and .65*h<w<1.55*h):
                continue
            poly = cv2.approxPolyDP(c,.055*cv2.arcLength(c,True),True)
            if len(poly)!=3 or abs(int(poly[poly[:,0,1].argmax(),0,0])-x-w/2)>w*.2:
                continue
            patch = value[y-2:y+h+2,x-2:x+w+2]
            if np.max([patch[:2].mean(),patch[-2:].mean(),patch[:,:2].mean(),patch[:,-2:].mean()])<78:
                candidates.append((.82,"enemy",4*x+2*w,4*y+2*h))
    if not candidates:
        return frame,state
    confidence,source,tx,ty = max(candidates)
    if confidence < .65:
        return frame,state
    state["confidence"] = confidence
    out = frame.copy()
    color = (255,229,0)
    diamond = np.int32([(tx,ty-14),(tx+10,ty),(tx,ty+14),(tx-10,ty)])
    if source != "minimap":
        cv2.circle(out,(tx,ty),19,color,1,cv2.LINE_AA)
    for width, ink in [(6,(22,28,34)),(3,color)]:
        if source != "minimap":
            cv2.polylines(out,[diamond],True,ink,width,cv2.LINE_AA)
        if tx < 420 or tx > 860 or source == "minimap":
            direction = 1 if tx >= 640 else -1
            for i in range(3):
                x = (1190 if direction == 1 else 90)+direction*i*14
                cv2.polylines(out,[np.int32([(x,342),(x+direction*10,354),(x,366)])],False,ink,width,cv2.LINE_AA)
    state.update(target=(tx,ty), source=source)
    return out,state


def save_frame(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), frame):
        raise IOError(f"Could not write {path}")
    return str(path.resolve())


def auto_battle_is_off(frame):
    # The gold C keycap at bottom left is visible on a manual combat turn.
    hsv = cv2.cvtColor(frame[607:621, 6:23], cv2.COLOR_BGR2HSV)
    glyph = cv2.inRange(hsv, (10,45,108), (45,255,255)) > 0
    return (np.mean(glyph[2:4,8:12]) >= .75
            and np.mean(glyph[4:10,7]) >= .8
            and np.mean(glyph[10:12,8:12]) >= .75
            and np.mean(glyph[5:9,10:13]) <= .15)


def classify(frame, *, uncertain=False):
    gray = cv2.cvtColor(cv2.resize(frame,(320,180)),cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray,55,130)
    def rings(roi, lo, hi):
        curves = cv2.findContours(roi,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]
        for c in curves:
            _,_,w,h = cv2.boundingRect(c)
            if lo <= w <= hi and .82*w <= h <= 1.2*w and cv2.contourArea(c) > .56*w*h:
                return True
        return False
    # Divergent Universe replaces the minimap with a station HUD.
    team = cv2.cvtColor(frame[179:415, 1105:1275], cv2.COLOR_BGR2HSV)
    hp = cv2.inRange(team, (38,65,90), (95,255,255))
    bars = {round((y-46)/62) for c in contours(hp) for x,y,w,h in [cv2.boundingRect(c)]
            if 0 <= x <= 50 and w >= 38 and h <= 6 and min(abs(y-row) for row in (46,109,171,234)) <= 4}
    if rings(edges[:54,:54], 22, 49) or len(bars) >= 3:
        return "EXPLORE_3D"
    if (edges[:23,257:].mean() > 45 and edges[12:102,:33].mean() > 55
            and edges[145:171,22:167].mean() > 65):
        return "COMBAT"
    if (rings(edges[133:,235:], 7, 32) and edges[:23,257:].mean() > 7
            and edges[12:102,:33].mean() > 7):
        return "COMBAT"
    # The map destination sheet has a pale right column and a dark header.
    sheet = gray[46:154,239:312]
    if np.mean(sheet > 195) > .68 and gray[24:33,239:312].mean() + 50 < sheet.mean():
        return "UI_2D"
    # Broad rectangular panels or rows of cards/buttons.
    boxes = cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]
    for c in boxes:
        _,_,w,h = cv2.boundingRect(c)
        if w*h > 1250 and w > 25 and h > 9 and cv2.contourArea(c) > .85*w*h:
            return "UI_2D"
    if (np.mean(gray < 50) > .5 and edges[25:155,45:275].mean() > 7):
        return "UI_2D"
    return "UNKNOWN" if uncertain else "EXPLORE_3D"
