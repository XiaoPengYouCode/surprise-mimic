const video = document.querySelector('#motion-video');
const playButton = document.querySelector('.play-button');
const motionLinks = [...document.querySelectorAll('.motion-nav a')];
const motions = new Map(motionLinks.map(link => [link.dataset.motion, {
  link,
  name: link.querySelector('span').textContent,
  reference: link.dataset.reference,
  source: link.getAttribute('href'),
  poster: link.querySelector('img').getAttribute('src'),
}]));
const motionName = document.querySelector('#motion-name');
const reference = document.querySelector('#motion-reference');
const file = document.querySelector('#motion-file');
let selected = motions.get('walk');

function showPoster() {
  video.controls = false;
  playButton.hidden = false;
}

function playMotion() {
  video.controls = true;
  video.play().catch(() => {
    // Native controls and the direct MP4 link remain available on failure.
  });
  if (document.activeElement === playButton) video.focus({ preventScroll: true });
  playButton.hidden = true;
}

function selectMotion(motion) {
  if (motion === selected) return;
  selected.link.removeAttribute('aria-current');
  motion.link.setAttribute('aria-current', 'true');
  selected = motion;

  video.pause();
  video.poster = motion.poster;
  video.src = motion.source;
  video.load();
  video.setAttribute('aria-label', motion.name + ' rollout');
  motionName.textContent = motion.name;
  reference.textContent = motion.reference;
  file.href = motion.source;
  showPoster();
}

const motionForHash = () => motions.get(location.hash.slice(1));
selectMotion(motionForHash() || selected);
showPoster();

playButton.addEventListener('click', playMotion);
for (const [id, motion] of motions) {
  motion.link.href = '#' + id;
  motion.link.addEventListener('click', event => {
    if (event.button !== 0 || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    if (location.hash !== '#' + id) history.pushState(null, '', '#' + id);
    selectMotion(motion);
    playMotion();
  });
}
window.addEventListener('hashchange', () => {
  const motion = motionForHash();
  if (motion || !location.hash) selectMotion(motion || motions.get('walk'));
});
