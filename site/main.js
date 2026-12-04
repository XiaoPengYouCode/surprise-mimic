const player = document.querySelector('.player');
const video = document.querySelector('#motion-video');
const poster = document.querySelector('.stage-poster');
const controls = document.querySelector('.player-controls');
const playButton = document.querySelector('#motion-play');
const actionLabel = playButton.querySelector('.player-action');
const seek = document.querySelector('#motion-seek');
const time = document.querySelector('#motion-time');
const fullscreenButton = document.querySelector('#motion-fullscreen');
const error = document.querySelector('.player-error');
const errorLink = error.querySelector('a');
const motionName = document.querySelector('#motion-name');
const reference = document.querySelector('#motion-reference');
const file = document.querySelector('#motion-file');
const outcome = document.querySelector('#motion-outcome');
const stopButton = document.querySelector('#motion-stop');
const results = new Map([...document.querySelectorAll('.result-table tbody tr')].map(row => [
  row.dataset.motion,
  row,
]));

const motions = new Map([...document.querySelectorAll('.motion-nav a')].map(link => [
  link.dataset.motion,
  {
    link,
    name: link.querySelector('span').textContent,
    reference: link.dataset.reference,
    source: link.getAttribute('href'),
    poster: link.querySelector('img').getAttribute('src'),
    result: results.get(link.dataset.motion),
  },
]));

let selected;
let playRequest = 0;
let scrubPointer;
let resumeAfterScrub = false;

function formatTime(seconds, showMinutes = seconds >= 60) {
  if (!showMinutes) return seconds.toFixed(2);
  const hundredths = Math.round(seconds * 100);
  const minutes = Math.floor(hundredths / 6000);
  const remainder = (hundredths % 6000 / 100).toFixed(2).padStart(5, '0');
  return minutes + ':' + remainder;
}

const framesPerSecond = () => Number(selected.result?.dataset.fps) || 25;

function updatePosition(position = video.currentTime) {
  const fps = framesPerSecond();
  const duration = Number.isFinite(video.duration)
    ? video.duration
    : Number(selected.result?.dataset.frames) / fps;
  const frameCount = Math.round(duration * fps);
  if (!(frameCount > 0)) {
    seek.disabled = true;
    seek.max = 0;
    seek.value = 0;
    seek.style.setProperty('--played', '0%');
    seek.removeAttribute('aria-valuetext');
    time.textContent = '0.00 s';
    return;
  }

  const frame = Math.min(frameCount - 1, Math.round(position * fps));
  seek.disabled = frameCount <= 1;
  seek.max = frameCount - 1;
  seek.value = frame;
  seek.style.setProperty('--played', (100 * frame / Math.max(1, frameCount - 1)) + '%');
  seek.setAttribute('aria-valuetext', position.toFixed(2) + ' seconds, frame ' + (frame + 1) + ' of ' + frameCount);
  time.textContent = formatTime(position, duration >= 60) + ' / ' + formatTime(duration)
    + (duration < 60 ? ' s' : '');
}

function updateAction() {
  const action = video.ended ? 'Replay' : video.paused ? 'Play' : 'Pause';
  playButton.dataset.action = action.toLowerCase();
  actionLabel.textContent = action;
}

function showNativeControls() {
  const returnFocus = controls.contains(document.activeElement);
  if (player.classList.contains('player-expanded')) setExpanded(false);
  delete player.dataset.view;
  controls.hidden = true;
  poster.hidden = true;
  video.controls = true;
  error.hidden = false;
  stopButton.hidden = true;
  if (returnFocus) errorLink.focus({ preventScroll: true });
}

function selectMotion(motion) {
  if (motion === selected) return;
  ++playRequest;
  const previous = selected || motions.get('walk');
  previous.link.removeAttribute('aria-current');
  selected = motion;
  motion.link.setAttribute('aria-current', 'true');

  video.pause();
  scrubPointer = undefined;
  resumeAfterScrub = false;
  poster.src = motion.poster;
  video.poster = motion.poster;
  player.dataset.view = 'poster';
  poster.hidden = false;
  video.controls = false;
  controls.hidden = false;
  error.hidden = true;
  video.setAttribute('aria-label', motion.name + ' rollout');
  motionName.textContent = motion.name;
  reference.textContent = motion.reference;
  file.href = motion.source;
  errorLink.href = motion.source;
  stopButton.hidden = !motion.result;
  if (motion.result) {
    const { stop, elapsed } = motion.result.dataset;
    const stopTime = Number(elapsed);
    outcome.textContent = stop + ' at ' + formatTime(stopTime) + (stopTime < 60 ? ' s' : '');
  } else {
    outcome.textContent = '';
  }

  if (video.getAttribute('src') !== motion.source) {
    video.preload = 'none';
    video.src = motion.source;
  }
  updateAction();
  updatePosition(0);
}

function playMotion() {
  const request = ++playRequest;
  if (video.ended) video.currentTime = 0;
  video.play().catch(failure => {
    if (request === playRequest && failure.name !== 'AbortError') showNativeControls();
  });
  updateAction();
}

function togglePlayback() {
  if (video.paused) {
    playMotion();
  } else {
    ++playRequest;
    video.pause();
    updatePosition();
  }
}

seek.addEventListener('pointerdown', event => {
  if (event.button !== 0) return;
  scrubPointer = event.pointerId;
  resumeAfterScrub = !video.paused;
  if (resumeAfterScrub) video.pause();
});

function finishScrub(event) {
  if (event.pointerId !== scrubPointer) return;
  scrubPointer = undefined;
  if (resumeAfterScrub) playMotion();
  resumeAfterScrub = false;
}

window.addEventListener('pointerup', finishScrub);
window.addEventListener('pointercancel', finishScrub);

function seekToFrame(frame) {
  video.preload = 'metadata';
  player.dataset.view = 'video';
  const position = frame / framesPerSecond();
  video.currentTime = position;
  updatePosition(position);
  updateAction();
}

seek.addEventListener('input', () => seekToFrame(seek.valueAsNumber));
stopButton.addEventListener('click', () => {
  ++playRequest;
  video.pause();
  seekToFrame(Number(selected.result.dataset.terminalFrame));
});

playButton.addEventListener('click', togglePlayback);
video.addEventListener('click', () => {
  if (!video.controls) togglePlayback();
});
video.addEventListener('playing', () => {
  // The first frame is ready, so the poster can fade out without a blank flash.
  if (!video.controls && !video.paused) player.dataset.view = 'video';
});
video.addEventListener('play', updateAction);
video.addEventListener('pause', updateAction);
video.addEventListener('timeupdate', () => {
  if (scrubPointer === undefined && !video.seeking) updatePosition();
});
video.addEventListener('loadedmetadata', () => updatePosition());
video.addEventListener('seeked', () => {
  updatePosition();
  updateAction();
});
video.addEventListener('ended', () => {
  if (!video.ended) return;
  if (!video.controls) player.dataset.view = 'poster';
  updatePosition();
  updateAction();
});
video.addEventListener('error', () => {
  if (video.error) showNativeControls();
});

const fullscreenElement = () => document.fullscreenElement || document.webkitFullscreenElement;
const requestFullscreen = player.requestFullscreen || player.webkitRequestFullscreen;
const exitFullscreen = document.exitFullscreen || document.webkitExitFullscreen;
const pageFullscreen = requestFullscreen && exitFullscreen
  && (document.fullscreenEnabled ?? document.webkitFullscreenEnabled ?? true);

function setExpanded(expanded) {
  player.classList.toggle('player-expanded', expanded);
  updateFullscreenAction();
  fullscreenButton.focus({ preventScroll: true });
}

fullscreenButton.addEventListener('click', async () => {
  if (player.classList.contains('player-expanded')) {
    setExpanded(false);
    return;
  }

  try {
    if (fullscreenElement()) {
      await exitFullscreen.call(document);
      return;
    }
    if (pageFullscreen) {
      await requestFullscreen.call(player);
      return;
    }
  } catch {
    // Fullscreen may be denied for an embedded or automated browser.
    if (fullscreenElement()) return;
  }

  if (video.webkitSupportsFullscreen && video.webkitEnterFullscreen) {
    try {
      video.webkitEnterFullscreen();
      return;
    } catch {
      // Keep the inline viewer available if Safari rejects native fullscreen.
    }
  }
  setExpanded(true);
});

function updateFullscreenAction() {
  const expanded = fullscreenElement() || player.classList.contains('player-expanded');
  const label = expanded ? 'Exit full screen' : 'Enter full screen';
  fullscreenButton.setAttribute('aria-label', label);
  fullscreenButton.title = label;
}

document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && player.classList.contains('player-expanded')) {
    setExpanded(false);
  }
});

document.addEventListener('focusin', event => {
  if (player.classList.contains('player-expanded') && !player.contains(event.target)) {
    playButton.focus({ preventScroll: true });
  }
});

document.addEventListener('fullscreenchange', updateFullscreenAction);
document.addEventListener('webkitfullscreenchange', updateFullscreenAction);

const motionForHash = () => motions.get(location.hash.slice(1));
selectMotion(motionForHash() || motions.get('walk'));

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

function syncMotionFromHistory() {
  const motion = motionForHash();
  if (motion || !location.hash) selectMotion(motion || motions.get('walk'));
}

window.addEventListener('popstate', syncMotionFromHistory);
window.addEventListener('hashchange', syncMotionFromHistory);
window.addEventListener('pageshow', syncMotionFromHistory);
