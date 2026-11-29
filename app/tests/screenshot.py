"""Screenshot the demo app with the stub CLIP (no Hugging Face download needed).

Usage: python app/tests/screenshot.py [out_dir]     (default /tmp/rebuild/shots)
Needs: pip install playwright; a Chrome/Chromium at /usr/bin/google-chrome (or set CHROME=...).
Streamlit scrolls an inner container, so the viewports are tall (3000 px) to capture the whole page.
"""
import io
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from conftest import APP_FILE, ROOT, scene  # noqa: E402

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/rebuild/shots")
CHROME = os.environ.get("CHROME", "/usr/bin/google-chrome")
CAPS = ["Firefighters battle a wildfire near homes outside Los Angeles on Tuesday",
        "The prime minister speaks to reporters outside parliament in London",
        "A football team celebrates winning the championship trophy in Madrid"]


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_app(port):
    env = dict(os.environ, OOC_STUB_CLIP="1")
    proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(APP_FILE), "--server.port", str(port),
                             "--server.headless", "true", "--browser.gatherUsageStats", "false"],
                            cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for _ in range(120):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=1)
            return proc
        except Exception:
            time.sleep(0.5)
    proc.kill()
    raise RuntimeError("streamlit did not start:\n" + proc.stdout.read().decode(errors="replace"))


def settle(page, timeout=90000):
    page.wait_for_selector("[data-testid='stApp']", timeout=timeout)
    page.wait_for_timeout(800)
    # wait for the running indicator to disappear
    deadline = time.time() + timeout / 1000
    while time.time() < deadline:
        if page.locator("[data-testid='stStatusWidget']").count() == 0:
            break
        page.wait_for_timeout(300)
    page.wait_for_timeout(1500)


def fill_and_run(page, photo, captions):
    page.locator("[data-testid='stFileUploader'] input[type='file']").first.set_input_files(str(photo))
    settle(page)
    for i, c in enumerate(captions):
        boxes = page.locator("[data-testid='stTextArea'] textarea, [data-testid='stTextInput'] input")
        if boxes.count() <= i:
            page.get_by_role("button", name="ompare").first.click()
            settle(page)
            boxes = page.locator("[data-testid='stTextArea'] textarea, [data-testid='stTextInput'] input")
        boxes.nth(i).fill(c)
        boxes.nth(i).press("Tab")
        settle(page)
    page.get_by_role("button", name="Analyze").first.click()
    # the first press also loads the model; wait until the results footnote is on screen and spinners are gone
    page.get_by_text("A prompt for human checking", exact=False).first.wait_for(timeout=240000)
    page.wait_for_function("() => !document.querySelector('[data-testid=\"stSpinner\"]')", timeout=60000)
    settle(page)
    page.wait_for_timeout(2500)  # let CSS transitions / gauges finish


def main():
    from playwright.sync_api import sync_playwright
    OUT.mkdir(parents=True, exist_ok=True)
    photo = Path(tempfile.mkdtemp()) / "street_scene.jpg"
    scene((1200, 800)).save(photo, "JPEG", quality=90)
    port = free_port()
    proc = start_app(port)
    url = f"http://127.0.0.1:{port}/"
    shots = []
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(executable_path=CHROME, args=["--no-sandbox"])

            def page_at(w, mobile=False):
                ctx = browser.new_context(viewport={"width": w, "height": 3000}, device_scale_factor=1,
                                          is_mobile=mobile, has_touch=mobile)
                p = ctx.new_page()
                p.goto(url)
                settle(p)
                return p

            p = page_at(1100)
            p.screenshot(path=str(OUT / "desktop_empty.png"))
            shots.append("desktop_empty")
            fill_and_run(p, photo, CAPS[:1])
            p.screenshot(path=str(OUT / "desktop_result.png"))
            shots.append("desktop_result")

            p = page_at(390, mobile=True)
            p.screenshot(path=str(OUT / "phone_empty.png"))
            fill_and_run(p, photo, CAPS[:1])
            p.screenshot(path=str(OUT / "phone_result.png"))
            shots.append("phone_result")

            p = page_at(1100)
            fill_and_run(p, photo, CAPS)
            p.screenshot(path=str(OUT / "desktop_compare.png"))
            shots.append("desktop_compare")

            p = page_at(390, mobile=True)
            fill_and_run(p, photo, CAPS)
            p.screenshot(path=str(OUT / "phone_compare.png"))
            shots.append("phone_compare")
            browser.close()
    finally:
        proc.terminate()
        try:
            out = proc.communicate(timeout=10)[0].decode(errors="replace")
        except Exception:
            proc.kill()
            out = ""
        if "Traceback" in out:
            print(out[-4000:])
    for s in shots:
        print(OUT / f"{s}.png")


if __name__ == "__main__":
    main()
