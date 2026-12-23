"""The two pages anyone can see when the jobs page has a login: what flywheel
is, and the login itself. Neither reads a config or the registry."""

REPO = "https://github.com/brianleach/flywheel"
LOGIN_ERRORS = {
    401: "That token is not right.",
    429: "Too many wrong tokens. Try again in a few minutes.",
}


def _page(title: str, body: str) -> str:
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<title>{title}</title><link rel="stylesheet" href="/welcome.css"></head>'
        f"<body>{body}</body></html>"
    )


WELCOME = _page(
    "flywheel: a model that gets better from its own use",
    f"""
<header>
  <p class="mark">flywheel</p>
  <h1>Your model, retrained every night on the box that serves it.</h1>
  <p class="lede">flywheel turns one machine into a continuous training loop. It serves
  your model by day, learns from what people asked it by night, and changes nothing
  until the new version proves it is better and you say yes.</p>
  <p class="links"><a class="button" href="/jobs">Open the jobs page</a>
  <a href="{REPO}">Get the code</a></p>
</header>
<main>
  <ol>
    <li><h2>Collect</h2><p>The day's questions become the next training set.</p></li>
    <li><h2>Label</h2><p>A larger model, or your own edits, supply the answers.</p></li>
    <li><h2>Train</h2><p>A small adapter, trained in the hours you give it.</p></li>
    <li><h2>Gate</h2><p>Old against new on questions neither has trained on.</p></li>
    <li><h2>Serve</h2><p>You approve the winner. Tomorrow's traffic starts the next turn.</p></li>
  </ol>
  <section><h2>Noise does not get promoted</h2><p>A candidate has to beat the current model
  by more than chance would explain, and then a person has to approve it. If a new version
  disappoints, one command puts the old one back.</p></section>
  <section><h2>Your data can stay home</h2><p>With the local-only policy, labeling, training,
  testing and serving all run on your own hardware, and the code refuses remote calls.</p></section>
  <section><h2>One file per model</h2><p>Describe a model in one config and run the same loop on
  a Mac, an AMD desktop or an NVIDIA box. No cluster, no queue, no database server.</p></section>
</main>
<footer><p>Open source, MIT licensed. <a href="{REPO}">flywheel on GitHub</a></p></footer>
""",
)


def login_page(status: int) -> str:
    error = LOGIN_ERRORS.get(status)
    problem = f'<p class="problem" role="alert">{error}</p>' if error else ""
    return _page(
        "flywheel login",
        '<main class="login"><p class="mark">flywheel</p><h1>This page is private</h1>'
        f'{problem}<form method="post" action="/login"><label for="token">Access token</label>'
        '<input id="token" name="token" type="password" autocomplete="current-password" '
        'required autofocus><button type="submit">Open the jobs page</button></form>'
        '<p><a href="/">What is flywheel?</a></p></main>',
    )
