"""Slides for the progress video: (html body, narration). Numbers come from the
repo's results (results/report.txt, results/calibrated/, calibration.json)."""

CSS = """
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@500;600;700&family=IBM+Plex+Sans:wght@400;500&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
:root{--paper:#F2F4F6;--ink:#0F1A24;--muted:#556270;--rule:#CFD7DF;--card:#FFFFFF;
--blue:#2a78d6;--orange:#eb6834;--ok:#1baf7a;--slow:#d99400;--dead:#e34948;--off:#9AA4AE;
--display:'Instrument Sans',system-ui,sans-serif;--body:'IBM Plex Sans',system-ui,sans-serif;--mono:'IBM Plex Mono',ui-monospace,monospace}
*{box-sizing:border-box}html,body{margin:0;width:1920px;height:1080px;overflow:hidden}
body{background:var(--paper);color:var(--ink);font-family:var(--body);font-size:34px;line-height:1.4}
.s{position:absolute;inset:0;padding:96px 120px 80px;display:flex;flex-direction:column;gap:40px}
.eyebrow{font-family:var(--mono);font-size:24px;letter-spacing:.12em;text-transform:uppercase;color:var(--blue)}
h1{font-family:var(--display);font-weight:700;font-size:96px;line-height:1.02;margin:0;letter-spacing:-.02em;text-wrap:balance}
h2{font-family:var(--display);font-weight:700;font-size:68px;line-height:1.06;margin:0;letter-spacing:-.015em;text-wrap:balance;max-width:1500px}
p{margin:0;max-width:1400px}.muted{color:var(--muted)}
.foot{position:absolute;left:120px;right:120px;bottom:56px;display:flex;justify-content:space-between;font-family:var(--mono);font-size:22px;color:var(--muted);border-top:2px solid var(--rule);padding-top:20px}
.row{display:flex;gap:32px}.card{background:var(--card);border:2px solid var(--rule);border-radius:10px;padding:36px 40px;flex:1;display:flex;flex-direction:column;gap:14px}
.card h3{font-family:var(--display);font-size:40px;margin:0}.card .k{font-family:var(--mono);font-size:24px;color:var(--muted)}
.mono{font-family:var(--mono)}.num{font-family:var(--mono);font-variant-numeric:tabular-nums}
table{border-collapse:collapse;font-size:32px;width:100%}th{font-family:var(--mono);font-size:22px;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);text-align:left;font-weight:500;padding:0 24px 16px 0;border-bottom:2px solid var(--ink)}
td{padding:18px 24px 18px 0;border-bottom:2px solid var(--rule);vertical-align:top}td.n{font-family:var(--mono);text-align:right}th.n{text-align:right}
.pill{display:inline-block;font-family:var(--mono);font-size:22px;padding:4px 14px;border-radius:999px;border:2px solid currentColor}
.flow{display:flex;align-items:stretch;gap:0}.step{flex:1;background:var(--card);border:2px solid var(--rule);padding:30px 28px;display:flex;flex-direction:column;gap:10px}
.step+.step{border-left:none}.step b{font-family:var(--display);font-size:40px}.step span{font-size:26px;color:var(--muted)}
.arrow{font-family:var(--mono);color:var(--blue)}
</style>
"""

FOOT = '<div class="foot"><span>Keeping three laptops training</span><span>{n} / {total}</span></div>'


def machine(name, sub, color, status):
    return f"""<div class="card"><span class="pill" style="color:{color};align-self:flex-start">{status}</span>
<h3>{name}</h3><span class="k">{sub}</span></div>"""


def dumbbell():
    """Best simple rule vs RL, % of Oracle, axis 80-100 (dot plot, so no zero baseline needed)."""
    rows = [("Easy", 97.9, 97.1, "about the same"), ("Realistic", 95.3, 94.7, "about the same"),
            ("Hard", 92.9, 96.1, "agent +3 points"), ("Chaos", 83.3, 95.5, "agent +12 points")]
    W, H, x0, x1, top, gap = 1680, 600, 260, 1240, 70, 120
    sx = lambda v: x0 + (v - 80) / 20 * (x1 - x0)
    g = []
    for v in range(80, 101, 5):
        g.append(f'<line x1="{sx(v)}" y1="{top-30}" x2="{sx(v)}" y2="{top+gap*3+40}" stroke="var(--rule)" stroke-width="2"/>'
                 f'<text x="{sx(v)}" y="{top+gap*3+84}" text-anchor="middle" font-family="IBM Plex Mono" font-size="24" fill="var(--muted)">{v}%</text>')
    for i, (lvl, rule, rl, ci) in enumerate(rows):
        y = top + i * gap
        g.append(f'<text x="0" y="{y+11}" font-family="Instrument Sans" font-weight="600" font-size="36" fill="var(--ink)">{lvl}</text>'
                 f'<line x1="{sx(rule)}" y1="{y}" x2="{sx(rl)}" y2="{y}" stroke="var(--muted)" stroke-width="3"/>'
                 f'<circle cx="{sx(rule)}" cy="{y}" r="15" fill="var(--orange)" stroke="var(--paper)" stroke-width="4"/>'
                 f'<circle cx="{sx(rl)}" cy="{y}" r="15" fill="var(--blue)" stroke="var(--paper)" stroke-width="4"/>'
                 f'<text x="{x1+70}" y="{y+11}" font-family="IBM Plex Mono" font-size="30" fill="var(--ink)">{ci}</text>')
    g.append(f'<text x="{x1+70}" y="{top-48}" font-family="IBM Plex Mono" font-size="22" fill="var(--muted)" letter-spacing="2">DIFFERENCE</text>')
    legend = ('<div class="row" style="gap:40px;font-size:28px"><span><svg width="26" height="26"><circle cx="13" cy="13" r="11" fill="#eb6834"/></svg> Simple fixed rule</span>'
              '<span><svg width="26" height="26"><circle cx="13" cy="13" r="11" fill="#2a78d6"/></svg> Our agent</span>'
              '<span class="muted">% of the perfect player · 30 new rounds per level</span></div>')
    return legend + f'<svg width="{W}" height="{H}" viewBox="-10 0 {W} {H}">{"".join(g)}</svg>'


def ring_bars():
    """Seconds per batch on the calibrated numbers: compute + gradient sharing, stacked, from 0."""
    rows = [("1 NVIDIA laptop alone", 6.448, 0.0), ("2 NVIDIA laptops", 1 / 0.31018, 4.0325),
            ("All 3 (with the Mac)", 1 / 0.36335, 4.0325 * 4 / 3)]
    W, x0, scale, top, gap = 1680, 470, 125, 30, 120
    g = []
    for i, (name, comp, comm) in enumerate(rows):
        y = top + i * gap
        g.append(f'<text x="0" y="{y+44}" font-family="Instrument Sans" font-weight="600" font-size="34" fill="var(--ink)">{name}</text>'
                 f'<rect x="{x0}" y="{y+10}" width="{comp*scale-2}" height="52" rx="4" fill="var(--blue)"/>')
        if comm:
            g.append(f'<rect x="{x0+comp*scale}" y="{y+10}" width="{comm*scale}" height="52" rx="4" fill="var(--orange)"/>')
        g.append(f'<text x="{x0+(comp+comm)*scale+20}" y="{y+48}" font-family="IBM Plex Mono" font-size="32" fill="var(--ink)">{comp+comm:.1f} s</text>')
    legend = ('<div class="row" style="gap:40px;font-size:28px"><span><svg width="26" height="26"><rect width="26" height="26" rx="4" fill="#2a78d6"/></svg> Computing</span>'
              '<span><svg width="26" height="26"><rect width="26" height="26" rx="4" fill="#eb6834"/></svg> Sending 20 MB of updates over 5 MB/s Wi-Fi</span>'
              '<span class="muted">seconds per training step · lower is better</span></div>')
    return legend + f'<svg width="{W}" height="350" viewBox="0 0 {W} 350">{"".join(g)}</svg>'


SLIDES = [
    ("""<div class="s" style="justify-content:center;gap:48px">
<div class="eyebrow">Final-year project · progress · 26 Oct 2026</div>
<h1>Keeping three laptops<br>training, even when they fail</h1>
<p style="font-size:40px" class="muted">An agent that notices problems and fixes them by itself, so training one AI model on a Mac and two Windows laptops keeps going.</p>
<div class="row" style="gap:20px;margin-top:20px">
<span class="pill" style="color:var(--ok)">Apple Mac · 8 GB</span>
<span class="pill" style="color:var(--ok)">Windows laptop 1 · NVIDIA</span>
<span class="pill" style="color:var(--ok)">Windows laptop 2 · NVIDIA</span></div></div>""",
     "This is our final year project. We built an agent that keeps three laptops training one AI model together, "
     "even when the laptops have problems. In the next few minutes we show what we built, what we measured, and what we found."),

    ("""<div class="s"><div class="eyebrow">The problem</div>
<h2>Three laptops train one model. Any of them can have a problem at any time.</h2>
<div class="row">""" + machine("Apple Mac", "8 GB memory", "var(--slow)", "slows down when hot")
     + machine("Windows laptop 1", "NVIDIA graphics card", "var(--dead)", "crashes")
     + machine("Windows laptop 2", "NVIDIA graphics card", "var(--orange)", "weak Wi-Fi") + """</div>
<p><b>What we measure:</b> <span class="muted">useful training done per hour. When one laptop has a problem, the other two wait, and that time is wasted.</span></p></div>""",
     "We have one Apple Mac and two Windows laptops with NVIDIA graphics cards. Together they train one AI model. "
     "But laptops crash, slow down when they get hot, and lose Wi-Fi. When one has a problem, the other two wait. "
     "So we measure useful training done per hour."),

    ("""<div class="s"><div class="eyebrow">What others have tried</div>
<h2>Research papers fix crashes or slowdowns, in big data centres.</h2>
<div class="row">
<div class="card"><span class="k">SOME PAPERS</span><h3>Fix crashes</h3><span>But they assume every machine is the same.</span></div>
<div class="card"><span class="k">OTHER PAPERS</span><h3>Find slow machines</h3><span>By comparing machines with each other, which fails when the machines are different.</span></div>
<div class="card"><span class="k">MISSING</span><h3>Both, on a few laptops</h3><span>One system that handles crashes and slowdowns, for a small mix of laptops on Wi-Fi.</span></div></div></div>""",
     "We read the research papers on this. Some fix crashes, others find slow machines. "
     "But they handle only one kind of problem, and they assume big data centres full of identical machines. "
     "Nobody handles both kinds of problems for a small group of different laptops on Wi-Fi. That is our gap."),

    ("""<div class="s"><div class="eyebrow">What the agent can do</div>
<h2>Notice the problem, pick one fix, apply it.</h2>
<table><tr><th>Fix</th><th class="n">Training pauses for</th></tr>
<tr><td>Share the work differently (give the slow laptop less)</td><td class="n">0.5 s</td></tr>
<tr><td>Switch a slow laptop to a lighter mode</td><td class="n">2 s</td></tr>
<tr><td>Remove a laptop from the group</td><td class="n">3 s</td></tr>
<tr><td>Bring a laptop back</td><td class="n">5 s</td></tr>
<tr><td>Or simply wait</td><td class="n">0 s</td></tr></table>
<p class="muted">Every fix costs a little time, so picking the wrong one wastes time.</p></div>""",
     "The agent watches each laptop, notices a problem, and picks one fix. It can share the work differently, "
     "switch a slow laptop to a lighter mode, remove a laptop, bring one back, or simply wait. "
     "Every fix pauses training for a moment, so the wrong fix wastes time."),

    ("""<div class="s"><div class="eyebrow">The practice world</div>
<h2>We built a computer copy of our laptops to practise on.</h2>
<table><tr><th>Level</th><th>What happens</th></tr>
<tr><td><b>Easy</b></td><td>One crash and a few slowdowns</td></tr>
<tr><td><b>Realistic</b></td><td>Wrong readings, false alarms, Wi-Fi delays, crashed laptops that come back</td></tr>
<tr><td><b>Hard</b></td><td>Problems that overlap, Wi-Fi slow for everyone</td></tr>
<tr><td><b>Chaos</b></td><td>Storms of problems, several crashes at once</td></tr></table></div>""",
     "We can't crash real laptops thousands of times, so we built a computer copy of our three laptops to practise on. "
     "It has four levels: easy, realistic, hard and chaos. Each level adds more problems, and problems that overlap."),

    ("""<div class="s"><div class="eyebrow">The agent</div>
<h2>It learns by trial and error, like a player getting better at a game.</h2>
<div class="row">
<div class="card"><span class="k">POINTS</span><h3>Reward for training</h3><span>It gains points when training keeps going, and loses points when training waits.</span></div>
<div class="card"><span class="k">SENSIBLE MOVES</span><h3>Only fixes that make sense</h3><span>It can't remove a laptop that is already removed.</span></div>
<div class="card"><span class="k">FAIR</span><h3>Trained 3 times</h3><span>We kept the best version, judged on rounds it never practised on.</span></div></div>
<p><span class="num" style="font-size:56px;color:var(--blue)">&lt; 1 ms</span> <span class="muted">per decision</span></p></div>""",
     "Our agent learns by trial and error, like a player getting better at a game. It gains points when training keeps going, "
     "and loses points when training waits. It only chooses fixes that make sense right now. "
     "We trained it three separate times, kept the best version, and it decides in less than a thousandth of a second."),

    ("""<div class="s"><div class="eyebrow">Testing</div>
<h2>First we tried to break it.</h2>
<div class="row">
<div class="card"><span class="k">RANDOM BUTTONS</span><h3>2 bugs found</h3><span>We pressed random buttons thousands of times and checked nothing impossible happened. Both bugs are fixed.</span></div>
<div class="card"><span class="k">MEASURING STICK</span><h3>A perfect player</h3><span>A version that knows every future problem in advance. It scores 100%, and we compare against it.</span></div></div></div>""",
     "Then we tried to break our own work. We pressed random buttons thousands of times and checked that nothing impossible happened. "
     "That found two bugs, which we fixed. To score fairly, we made a perfect player that knows every future problem in advance. "
     "It scores one hundred percent, and we compare everything against it."),

    ("""<div class="s"><div class="eyebrow">Results</div>
<h2>Calm: a simple rule is enough. Messy: our agent wins.</h2>""" + dumbbell() + "</div>",
     "Here are the results, on thirty new rounds for each level. When things are calm, a simple fixed rule does as well as our agent. "
     "As things get messier, our agent pulls ahead. On the hardest level it reaches about ninety-six percent, and the simple rule only eighty-three."),

    (None,
     "This is a replay of one round from the hardest level. The blue line is our agent, orange is the simple rule, and the dashed line is the perfect player. "
     "On the right you can see what our agent does. When the Wi-Fi gets bad, it leaves out the Mac and one Windows laptop, and keeps training on the healthiest one. "
     "When a laptop dies, it removes it within seconds and brings the other one back. "
     "It ends at ninety-eight percent of the perfect player. The simple rule ends at seventy-six."),

    ("""<div class="s"><div class="eyebrow">Real laptops</div>
<h2>We measured training on the real Mac.</h2>
<table><tr><th>AI model size</th><th class="n">Word pieces per second</th><th class="n">Memory used</th></tr>
<tr><td>Small (0.5 billion)</td><td class="n">874</td><td class="n">1.3 GB</td></tr>
<tr><td><b>Medium (1.5 billion)</b></td><td class="n">109</td><td class="n">2.3 GB</td></tr>
<tr><td>Large (3 billion)</td><td class="n">4</td><td class="n">3.3 GB, runs out with apps open</td></tr></table>
<p class="muted">The Windows laptops and the Wi-Fi are not measured yet.</p></div>""",
     "Next, we measured real training on the Mac. The medium model trains at about one hundred and nine word pieces per second, "
     "using 2.3 gigabytes of memory. The large model fits, but becomes very slow when other apps are open, because the Mac runs out of memory. "
     "The Windows laptops and the Wi-Fi are not measured yet."),

    ("""<div class="s"><div class="eyebrow">A surprise from the real numbers</div>
<h2>On slow Wi-Fi, one laptop alone beats all three together.</h2>""" + ring_bars() + """
<p>Three laptops only win when Wi-Fi is faster than about <b class="num">7 MB/s</b>. <span class="muted">The Windows speed and Wi-Fi speed here are still guesses.</span></p></div>""",
     "Putting the Mac's real numbers into the practice world gave a surprise. After every step, the laptops must send each other twenty megabytes of updates. "
     "On slow Wi-Fi, that takes longer than the Mac saves by helping. So one fast laptop alone is quicker than all three together. "
     "Three laptops only win when the Wi-Fi is faster than about seven megabytes per second."),

    ("""<div class="s"><div class="eyebrow">Not done yet, and the plan</div>
<h2>With the real numbers, the agent needs one more fix.</h2>
<table><tr><th>Step</th><th>What</th></tr>
<tr><td class="mono">Now</td><td>The agent does well on the harder levels but badly on the easy one. One of its inputs is on the wrong scale; we know the fix.</td></tr>
<tr><td class="mono">1</td><td>Measure both Windows laptops and the Wi-Fi</td></tr>
<tr><td class="mono">2</td><td>Update the practice world and retrain the agent</td></tr>
<tr><td class="mono">3</td><td>Run all three real laptops together, with the agent in charge</td></tr></table>
<p style="font-size:44px;font-family:var(--display);font-weight:600;margin-top:10px">Thank you.</p></div>""",
     "What is not done yet: with the real numbers, the agent does well on the harder levels but badly on the easy one. "
     "One of its inputs is on the wrong scale, and we know the fix. Next, we measure both Windows laptops and the Wi-Fi, "
     "update the practice world, retrain the agent, and then run all three real laptops together. Thank you."),
]
