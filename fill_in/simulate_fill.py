"""Click through the fill-in study in a headless browser (local test).

usage: python3 simulate_fill.py BASE_URL N [--withsquare K] [--shots DIR]
"""
import argparse, asyncio, os, random
from playwright.async_api import async_playwright

ap = argparse.ArgumentParser()
ap.add_argument("base")
ap.add_argument("n", type=int)
ap.add_argument("--withsquare", type=int, default=None)
ap.add_argument("--shots", default="")
args = ap.parse_args()


async def run(browser, k):
    rng = random.Random(k)
    pg = await browser.new_page(viewport={"width": 1200, "height": 800})
    errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    await pg.route("https://app.prolific.com/**", lambda r: r.fulfill(status=200, body="stub"))
    url = f"{args.base}?PROLIFIC_PID=P{k}&STUDY_ID=S&SESSION_ID=X{k}"
    if args.withsquare is not None:
        url += f"&withsquare={args.withsquare}"
    await pg.goto(url)
    shot = 0

    async def snap(name):
        nonlocal shot
        if args.shots and k == 1:
            os.makedirs(args.shots, exist_ok=True)
            shot += 1
            await pg.screenshot(path=f"{args.shots}/{shot:02d}_{name}.png")

    await pg.wait_for_selector("input[type=checkbox]")
    await snap("consent")
    await pg.check("input[type=checkbox]")
    await pg.click("button:has-text('Continue')")
    await pg.wait_for_selector("button:has-text('Start the practice')")
    await snap("intro")
    await pg.click("button:has-text('Start the practice')")
    n = 0
    while True:
        await pg.wait_for_timeout(350)
        if await pg.locator("button:has-text('Finish')").count():
            break
        if await pg.locator("button:has-text('Start')").count():
            await pg.click("button:has-text('Start')")
            continue
        box = pg.locator("textarea.PennController-answer")
        if await box.count() and await box.is_enabled():
            n += 1
            if n == 1:
                await snap("trial")
                await pg.click("button.PennController-next")        # empty -> warning
                await pg.wait_for_timeout(200)
                await pg.keyboard.type("in for")                     # two words -> warning
                await pg.keyboard.press("Enter")
                await pg.wait_for_timeout(200)
                await snap("warning")
                await box.fill("")
            await pg.keyboard.type(rng.choice(["in", "for", "within", "In "]))
            await pg.keyboard.press("Enter")                         # Enter submits
            continue
        nxt = pg.locator("button:has-text('Next')")
        if await nxt.count():
            if n == 1:
                await snap("feedback")
            await nxt.first.click()
    await snap("final")
    await pg.click("button:has-text('Yes')")
    await pg.fill("textarea.PennController-about", "prepositions")
    await pg.click("button:has-text('Finish')")
    await pg.wait_for_url("https://app.prolific.com/**", timeout=20000)
    print(f"participant {k}: {n} questions typed, redirected, errors: {errors or 'none'}")
    await pg.close()


async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch()
        for k in range(1, args.n + 1):
            await run(b, k)
        await b.close()

asyncio.run(main())
