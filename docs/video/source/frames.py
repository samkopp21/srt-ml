import json, sys, asyncio
from playwright.async_api import async_playwright
html=open('intro2.html').read().replace('__LOSS__',json.dumps(json.load(open('loss.json')))).replace('__MACRO__',open('macro.json').read())
open('built.html','w').write(html)
async def main(times, out):
    async with async_playwright() as p:
        b=await p.chromium.launch(executable_path='/usr/bin/google-chrome',args=['--allow-file-access-from-files'])
        pg=await b.new_page(viewport={'width':1920,'height':1080})
        errs=[]; pg.on('pageerror',lambda e:errs.append(str(e))); pg.on('console',lambda m: errs.append(m.text) if m.type=='error' else None)
        await pg.goto('file:///home/claude/video/built.html'); print(await pg.evaluate('prepare()'))
        for t in times:
            await pg.evaluate(f'render({t})')
            await pg.screenshot(path=f'{out}/f_{t:05.1f}.jpg',type='jpeg',quality=85)
        print('errors',errs[:5]); await b.close()
asyncio.run(main([float(x) for x in sys.argv[2:]], sys.argv[1]))
