import ctypes as c,sys,time,os,cv2,numpy as np
from ctypes import wintypes as t
from lumine2_client.env.windows_input import set_key as key,set_mouse_button as btn
from game_window import u,g,h,p,w,y,check,output
s=time.sleep
for i,a in enumerate(sys.argv[1].split()):
 check()
 if a[0] in 'sxt' and len(a)==1:
  dc=u.GetDC(0);m=g.CreateCompatibleDC(dc);b=g.CreateCompatibleBitmap(dc,w,y);old=g.SelectObject(m,b)
  try:
   g.BitBlt(m,0,0,w,y,dc,p.x,p.y,0xcc0020)
   im=np.zeros((y,w,4),np.uint8);info=(c.c_int*10)(40,w,-y,2097153)
   g.GetDIBits(m,b,0,y,c.c_void_p(im.ctypes.data),info,0)
   f=str(output / ('jadeMap%d.jpg'%i))
   if a=='t':cv2.imwrite(f,cv2.resize(im,(960,540),interpolation=cv2.INTER_AREA)[:122,:315],[1,68]);print(f);continue
   cv2.imwrite(f,cv2.resize(im,(960,540) if a=='x' else (768,432),interpolation=cv2.INTER_AREA),[1,68 if a=='x' else 65]);print(f)
  finally:g.SelectObject(m,old);g.DeleteObject(b);g.DeleteDC(m);u.ReleaseDC(0,dc)
 elif a.startswith('_'):s(float(a[1:]))
 elif a=='drag':
  u.SetCursorPos(int(.79*w),int(.55*y));s(.12);check()
  try:
   btn('left',True);s(.1)
   for j in range(31):
    check();u.SetCursorPos(int((.79-.02*j)*w),int(.55*y));s(.022)
  finally:btn('left',False)
  s(1)
 elif ',' in a:
  x,b,*z=map(int,a.split(','))
  u.mouse_event(32769,round(x*65535/960),round(b*65535/540),0,0);s(.025);check();q=t.POINT();u.GetCursorPos(c.byref(q));print(w,y,p.x,p.y,q.x,q.y)
  if z:
   for j in range(abs(z[0])):check();u.mouse_event(2048,0,0,120 if z[0]>0 else -120,0);s(.035)
  else:
   assert abs(q.x-x*w/960)<10 and abs(q.y-b*y/540)<10
   try:print(btn('left',True));s(.09)
   finally:btn('left',False)
  s(.6)
 else:
  try:key(a,True);s(.1)
  finally:key(a,False)
  s(.85)
