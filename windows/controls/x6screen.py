import ctypes as c,sys,time,os,cv2,numpy as np
from ctypes import wintypes as t
from lumine2_client.env.windows_input import set_key as key,set_mouse_button as btn
from game_window import u,g,h,p,w,y,check,output
s=time.sleep
for i,a in enumerate(sys.argv[1].split()):
 check()
 if a[0] in 'sxtn' and len(a)==1:
  dc=u.GetDC(0);m=g.CreateCompatibleDC(dc);b=g.CreateCompatibleBitmap(dc,w,y);old=g.SelectObject(m,b)
  try:
   g.BitBlt(m,0,0,w,y,dc,p.x,p.y,0xcc0020)
   im=np.zeros((y,w,4),np.uint8);info=(c.c_int*10)(40,w,-y,2097153)
   g.GetDIBits(m,b,0,y,c.c_void_p(im.ctypes.data),info,0)
   f=str(output / ('x6screen%d.jpg'%i))
   if a=="t":cv2.imwrite(f,cv2.resize(im,(960,540),interpolation=cv2.INTER_AREA)[25:170,183:850],[1,68]);print(f);continue
   cv2.imwrite(f,cv2.resize(im,(960,540) if a=='x' else (480,270) if a=='n' else (768,432),interpolation=cv2.INTER_AREA),[1,68 if a=='x' else 65]);print(f)
  finally:g.SelectObject(m,old);g.DeleteObject(b);g.DeleteDC(m);u.ReleaseDC(0,dc)
 elif a.startswith("@"):
  from lumine2_client.env.windows_input import move_mouse
  move_mouse(int(a[1:]),0);s(.5)
 elif a.startswith("!"):
  for j in range(int(a[1:])):
   check()
   try:key("space",True);s(.065)
   finally:key("space",False)
   s(.22)
 elif a.startswith('_'):
  stop=time.monotonic()+float(a[1:])
  while time.monotonic()<stop:check();s(min(2,max(0,stop-time.monotonic())))
 elif a=='hit':
  try:btn('left',True);s(.1)
  finally:btn('left',False)
  s(.6)
 elif a=='speed':
  print('Speed toggle disabled')
 elif a=='wait':
  for attempt in range(80):
   check()
   dc=u.GetDC(0)
   try:colors=[g.GetPixel(dc,p.x+round(w*xx/960),p.y+round(y*447/540)) for xx in (402,423,534,552)]
   finally:u.ReleaseDC(0,dc)
   if all(min(k&255,(k>>8)&255,(k>>16)&255)>173 for k in colors):
    s(.65);check()
    dc=u.GetDC(0)
    try:cs=[g.GetPixel(dc,p.x+round(w*xx/960),p.y+round(y*447/540)) for xx in (402,423,534,552)]
    finally:u.ReleaseDC(0,dc)
    if not all(min(k&255,(k>>8)&255,(k>>16)&255)>173 for k in cs):continue
    u.SetCursorPos(p.x+w//2,p.y+round(y*447/540));s(.08);check()
    try:btn('left',True);s(.1)
    finally:btn('left',False)
    s(8);break
   s(1.7)
 elif a.startswith('~'):
  x1,y1,x2,y2=map(int,a[1:].split(','))
  def pos(xi,yi):u.SetCursorPos(p.x+int(w*xi/960),p.y+int(y*yi/540))
  pos(x1,y1);s(.08);check()
  try:
   btn('left',True);s(.1)
   for j in range(1,13):
    check();pos(x1+(x2-x1)*j/12,y1+(y2-y1)*j/12);s(.016)
   s(.09)
  finally:btn('left',False)
  s(.22)
 elif ',' in a:
  x,b,*z=map(int,a.split(','))
  u.mouse_event(32769,round(x*65535/960),round(b*65535/540),0,0);s(.025);check();q=t.POINT();u.GetCursorPos(c.byref(q));print(w,y,p.x,p.y,q.x,q.y)
  if z:
   for j in range(abs(z[0])):check();u.mouse_event(2048,0,0,120 if z[0]>0 else -120,0);s(.035)
  else:
   assert abs(q.x-x*w/960)<10 and abs(q.y-b*y/540)<10
   try:print(btn('left',True));s(.11)
   finally:btn('left',False)
  s(.27)
 else:
  a,_,d=a.partition(":")
  try:key(a,True);s(float(d or ".1"))
  finally:key(a,False)
  s(.32 if d else .7)
