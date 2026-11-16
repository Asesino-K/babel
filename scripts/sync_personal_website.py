"""Copy the verified static runtime into the user's selected existing website."""
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

repo = Path(__file__).resolve().parents[1]
website = Path('/Users/chenyitong/Downloads/code/personal-website')
dist = repo/'observatory/dist'
if 'src="/assets/' in (dist/'index.html').read_text() or 'href="/assets/' in (dist/'index.html').read_text():
    raise ValueError('Build BABEL with npm --prefix observatory run build -- --base=./ before subpath publication')
target = website/'public/projects/course-works/babel'
course = website/'app/projects/course-works/page.tsx'
showcase = website/'components/ProjectShowcase.tsx'
headers = website/'public/_headers'
backup = Path(tempfile.mkdtemp(prefix='babel-release-'))
for source in [target, course, showcase, headers]:
    destination = backup/source.relative_to(website)
    if source.is_dir():
        shutil.copytree(source, destination)
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)

files = [Path(name) for name in ['index.html', 'data.json', 'exhibition.json', 'simulator.json', 'training-demo.json', 'animation.json', 'animation-detail.json']]
files += [p.relative_to(dist) for p in (dist/'journey').glob('*.json')]
files += [p.relative_to(dist) for p in (dist/'acquisition').rglob('*.json')]
files += [p.relative_to(dist) for p in (dist/'laboratory').iterdir() if p.is_file()]
files += [p.relative_to(dist) for p in (dist/'assets').rglob('*') if p.is_file()]
files += [p.relative_to(dist) for p in (dist/'fonts').rglob('*') if p.is_file()]
files += [p.relative_to(dist) for p in (dist/'art-direction').glob('*.webp')]
for relative in files:
    destination = target/relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(dist/relative, destination)

html = (target/'index.html').read_text()
html = html.replace('<title>BABEL Observatory</title>', '<title>BABEL Simulator — Lumen Chen Course Works</title>')
html = html.replace('<body>', '<body><a href="/projects/course-works" style="position:relative;z-index:1;display:block;padding:10px 4%;background:rgba(12,25,27,.88);color:#e8e8df;font:13px/1.5 sans-serif;text-underline-offset:4px">← Course Works / Lumen Chen</a>')
(target/'index.html').write_text(html)

text = course.read_text()
text = text.replace('Explore recorded results through a civilization atlas, a scientific observatory, or an archival laboratory.',
                    'Follow neural communication step by step, compare independent populations, inspect first contact, and replay a real PyTorch training run.')
text = text.replace('href="/projects/course-works/babel/index.html?study=atlas">Open BABEL exhibition',
                    'href="/projects/course-works/babel/index.html?simulator=replay">Open interactive BABEL simulator')
text = text.replace('?simulator=replay">Open interactive BABEL simulator', '?simulator=animation">Open interactive BABEL simulator')
text = text.replace('?simulator=journey">Open interactive BABEL simulator', '?simulator=animation">Open interactive BABEL simulator')
needle = '            <p className={styles.description}>Scientific measurements'
links = '''            <p><a className={styles.textLink} href="/projects/course-works/babel/index.html?simulator=independent">Independent origins</a>{" / "}<a className={styles.textLink} href="/projects/course-works/babel/index.html?simulator=contact">First contact</a>{" / "}<a className={styles.textLink} href="/projects/course-works/babel/index.html?simulator=generations">Cultural transmission</a></p>
            <p><a className={styles.textLink} href="/projects/course-works/babel/index.html?simulator=live">Real training recording & local training room</a>{" / "}<a className={styles.textLink} href="/projects/course-works/babel/index.html?study=atlas">Civilization atlas</a></p>
'''
if '?simulator=independent' not in text:
    if needle not in text:
        raise ValueError('Course Works markup changed; inspect before replacing')
    text = text.replace(needle, links+needle)
# Keep the historical destinations while exposing the integrated rooms.
old = '            <p className={styles.description}>Scientific measurements'
if '?simulator=neural' not in text:
    room_links = [
        [('neural','Neural Laboratory'),('genesis','Language Genesis'),('atlas','Civilization Atlas')],
        [('first-contact','First Contact'),('protocol','Protocol Explorer'),('evolution','Language Evolution')],
    ]
    lines = []
    for row in room_links:
        links = '{" / "}'.join(f'<a className={{styles.textLink}} href="/projects/course-works/babel/index.html?simulator={room}">{label}</a>' for room,label in row)
        lines.append('            <p>'+links+'</p>')
    if old not in text:
        raise ValueError('Course Works evidence paragraph missing')
    text=text.replace(old,'\n'.join(lines)+'\n'+old)
course.write_text(text)

text = showcase.read_text()
text = text.replace('href: "/projects/course-works/babel/index.html"', 'href: "/projects/course-works/babel/index.html?simulator=replay"')
text = text.replace('href: "/projects/course-works/babel/index.html?simulator=replay"', 'href: "/projects/course-works/babel/index.html?simulator=journey"')
text = text.replace('href: "/projects/course-works/babel/index.html?simulator=journey"', 'href: "/projects/course-works/babel/index.html?simulator=animation"')
text = text.replace('An interactive course project exploring artificial communication through an atlas.',
                    'Watch real neural communication step by step, compare populations, and inspect language contact.')
showcase.write_text(text)

text = headers.read_text()
for route in ['/acquisition/index.json', '/acquisition/*', '/', '/index.html', '/simulator.json', '/training-demo.json', '/animation.json', '/animation-detail.json', '/journey/*', '/laboratory/*']:
    rule = '/projects/course-works/babel'+route+'\n  Cache-Control: no-cache\n'
    if rule not in text:
        text += '\n'+rule
headers.write_text(text)

manifest = {relative.as_posix(): hashlib.sha256((target/relative).read_bytes()).hexdigest() for relative in files}
(repo/'docs/design/WEBSITE_BUNDLE_MANIFEST.json').write_text(json.dumps(manifest, indent=2))
print(f'Synchronized {len(files)} runtime files. Backups: {backup}')
print('Updated Course Works and homepage Work entry; no Git operations or secret/config changes.')
