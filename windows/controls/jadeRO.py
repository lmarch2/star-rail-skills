import ctypes as c,sys,time,os,cv2,numpy as np
from ctypes import wintypes as t
from lumine2_client.env.windows_input import set_key as key,set_mouse_button as btn
from game_window import u,g,h,p,w,y,check,output
s=time.sleep
for i,a in enumerate(sys.argv[1].split()):
 check()
 if a[0] in 'sx' and len(a)==1:
  dc=u.GetDC(0);m=g.CreateCompatibleDC(dc);b=g.CreateCompatibleBitmap(dc,w,y);old=g.SelectObject(m,b)
  try:
   g.BitBlt(m,0,0,w,y,dc,p.x,p.y,0xcc0020)
   im=np.zeros((y,w,4),np.uint8);info=(c.c_int*10)(40,w,-y,2097153)
   g.GetDIBits(m,b,0,y,c.c_void_p(im.ctypes.data),info,0)
   f=str(output / ('jadeRO%d.jpg'%i))
   cv2.imwrite(f,cv2.resize(im,(960,540) if a=='x' else (768,432),interpolation=cv2.INTER_AREA),[1,68 if a=='x' else 65]);print(f)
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
 elif a.startswith('_'):s(float(a[1:]))
 elif ',' in a:
  x,b,*z=map(int,a.split(','))
  u.mouse_event(32769,round(x*65535/960),round(b*65535/540),0,0);s(.025);check();q=t.POINT();u.GetCursorPos(c.byref(q));print(w,y,p.x,p.y,q.x,q.y)
  if z:
   for j in range(abs(z[0])):check();u.mouse_event(2048,0,0,120 if z[0]>0 else -120,0);s(.035)
  else:
   assert abs(q.x-x*w/960)<10 and abs(q.y-b*y/540)<10
   try:print(btn('left',True));s(.11)
   finally:btn('left',False)
  s(.6)
 else:
  a,_,d=a.partition(":")
  try:key(a,True);s(float(d or ".1"))
  finally:key(a,False)
  s(.45 if d else .85)
