const clamp = (value) => Math.min(Math.max(value, 0), 1);

export const ease = (value) => {
  const share = clamp(value);
  return share * share * (3 - 2 * share);
};

export const mix = (from, to, share) => from + (to - from) * share;

export const mixCamera = (from, to, share) => ({
  x: mix(from.x, to.x, share),
  y: mix(from.y, to.y, share),
  width: Math.exp(mix(Math.log(from.width), Math.log(to.width), share)),
  height: Math.exp(mix(Math.log(from.height), Math.log(to.height), share)),
  angle: mix(from.angle, to.angle, share),
});
