// Fetches the page again and swaps only the parts that changed, so scroll
// position, opened lists and keyboard focus stay where they are.
const EVERY_MS = 5000;
const lost = document.getElementById("lost");

function swap(old, fresh) {
  for (const box of old.querySelectorAll("details[open]")) {
    const twin = box.id && fresh.querySelector("#" + CSS.escape(box.id));
    if (twin) twin.open = true;
  }
  if (old.isEqualNode(fresh)) return;
  const focused = old.contains(document.activeElement) && document.activeElement.id;
  old.replaceWith(fresh);
  if (focused) document.getElementById(focused)?.focus({ preventScroll: true });
}

function update(page) {
  const names = (root) => [...root.querySelectorAll("[data-part]")].map((p) => p.id).join();
  if (names(document) !== names(page)) {
    document.querySelector("main").replaceWith(page.querySelector("main"));
  }
  for (const old of document.querySelectorAll("[data-part]")) {
    const fresh = page.getElementById(old.id);
    if (fresh) swap(old, fresh);
  }
}

async function refresh() {
  if (document.hidden || !getSelection().isCollapsed) return;
  try {
    const response = await fetch(location.pathname, { signal: AbortSignal.timeout(EVERY_MS * 3) });
    /* The login ended. */
    if (response.redirected) return location.assign(response.url);
    if (!response.ok) throw new Error(response.status);
    update(new DOMParser().parseFromString(await response.text(), "text/html"));
    lost.textContent = "";
  } catch {
    const text = "Cannot reach flywheel ui. This is the last thing it said.";
    if (lost.textContent !== text) lost.textContent = text;
  }
}

async function loop() {
  await refresh();
  setTimeout(loop, EVERY_MS);
}

document.addEventListener("visibilitychange", refresh);
setTimeout(loop, EVERY_MS);
