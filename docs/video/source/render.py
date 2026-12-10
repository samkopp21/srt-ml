import json, asyncio, subprocess, os
from playwright.async_api import async_playwright
html=open('intro2.html').read().replace('__LOSS__',json.dumps(json.load(open('loss.json')))).replace('__MACRO__',open('macro.json').read())
open('built.html','w').write(html)
CH=[(0,16),(16,31.4),(31.4,44.4),(44.4,59.6),(59.6,72.6),(72.6,83.8),(83.8,94.0),(94.0,102.4),(102.4,110.2)]
async def main():
    async with async_playwright() as p:
        b=await p.chromium.launch(executable_path='/usr/bin/google-chrome')
        pg=await b.new_page(viewport={'width':1920,'height':1080})
        await pg.goto('file:///home/claude/video/built.html'); await pg.evaluate('prepare()')
        os.makedirs('parts',exist_ok=True)
        for ci,(a,bb) in enumerate(CH):
            f0,f1=round(a*30),round(bb*30)
            tmp=f'parts/tmp_{ci}.mp4'
            ff=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','image2pipe','-framerate','30','-c:v','mjpeg','-i','-','-c:v','libx264','-preset','veryfast','-crf','18','-pix_fmt','yuv420p','-r','30',tmp],stdin=subprocess.PIPE)
            for f in range(f0,f1):
                await pg.evaluate(f'render({f/30})')
                ff.stdin.write(await pg.screenshot(type='jpeg',quality=92))
            ff.stdin.close(); rc=ff.wait()
            if rc==0: os.replace(tmp,f'parts/p_{ci}.mp4')
            print('chunk',ci,rc,flush=True)
        await b.close()
asyncio.run(main())
