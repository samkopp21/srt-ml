import json, asyncio, subprocess, os, sys
from playwright.async_api import async_playwright
W=json.load(open('voice/warp.json'))
html=open('intro3.html').read().replace('__LOSS__',json.dumps(json.load(open('loss.json')))).replace('__MACRO__',open('macro.json').read()).replace('__WARP__',json.dumps(W['knots']))
open('built3.html','w').write(html)
total=W['total']; NF=round(total*30); NCH=10
async def main():
    async with async_playwright() as p:
        b=await p.chromium.launch(executable_path='/usr/bin/google-chrome')
        pg=await b.new_page(viewport={'width':1920,'height':1080})
        await pg.goto('file:///home/claude/video/built3.html'); await pg.evaluate('prepare()')
        os.makedirs('parts3',exist_ok=True)
        if len(sys.argv)>1:
            for t in sys.argv[1:]:
                await pg.evaluate(f'renderN({t})'); await pg.screenshot(path=f'stills/n_{float(t):06.1f}.jpg',type='jpeg',quality=85)
            await b.close(); return
        for ci in range(NCH):
            f0,f1=ci*NF//NCH,(ci+1)*NF//NCH
            if os.path.exists(f'parts3/p_{ci}.mp4'): continue
            tmp=f'parts3/tmp_{ci}.mp4'
            ff=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','image2pipe','-framerate','30','-c:v','mjpeg','-i','-','-c:v','libx264','-preset','veryfast','-crf','18','-pix_fmt','yuv420p','-r','30',tmp],stdin=subprocess.PIPE)
            for f in range(f0,f1):
                await pg.evaluate(f'renderN({f/30})')
                ff.stdin.write(await pg.screenshot(type='jpeg',quality=92))
            ff.stdin.close(); rc=ff.wait()
            if rc==0: os.replace(tmp,f'parts3/p_{ci}.mp4')
            print('chunk',ci,rc,flush=True)
        await b.close()
asyncio.run(main())
