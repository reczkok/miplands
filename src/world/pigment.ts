import { d } from 'typegpu';
import ink from '../../art/bracken/props/ink.json';

export function pigment(name: keyof typeof ink.pigments) {
  const [r, g, b] = ink.pigments[name].map((v) => {
    const channel = v / 255;
    return channel <= 0.04045 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4;
  });
  return d.vec3f(r!, g!, b!);
}
