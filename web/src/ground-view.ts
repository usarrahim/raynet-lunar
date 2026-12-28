// The 1 km piece of ground in 3D, with the signal painted on it. 1 unit = 1 m, no vertical stretch.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { SCENE, type Ground } from "./ground";
import { SIZE } from "./terrain";

const VERTEX = `varying vec2 vUv; varying vec2 vP;
void main() { vUv = uv; vP = position.xz; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;
const FRAGMENT = `uniform sampler2D ground; uniform sampler2D signal; uniform vec2 corner; uniform vec2 tx; uniform float wave; uniform vec3 night;
varying vec2 vUv; varying vec2 vP;
void main() {
  float light = texture2D(ground, vUv).r;
  vec3 colour = vec3(0.86, 0.845, 0.82) * light;
  vec2 w = (vP - corner + 0.5) / ${SIZE}.0;
  if (w.x > 0.0 && w.y > 0.0 && w.x < 1.0 && w.y < 1.0) {
    vec4 s = texture2D(signal, w);
    float d = distance(vP, tx);
    float a = s.a * smoothstep(wave, wave - 24.0, d);
    colour = mix(colour, s.rgb / max(s.a, 0.001) * (0.4 + 0.72 * light), 0.9 * a);
    colour += vec3(0.5) * smoothstep(9.0, 0.0, abs(d - wave)) * step(wave, 379.0);
    vec2 e = min(w, 1.0 - w) * ${SIZE}.0;
    colour = mix(colour, vec3(1.0), 0.45 * (1.0 - smoothstep(0.6, 1.8, min(e.x, e.y))));
  }
  float edge = smoothstep(505.0, 400.0, length(vP));
  gl_FragColor = vec4(mix(night, colour, edge), 1.0);
}`;

export class GroundView {
  readonly scene = new THREE.Scene();
  readonly camera = new THREE.PerspectiveCamera(42, 1, 1, 6000);
  readonly controls: OrbitControls;
  height = new Float32Array(0);
  private readonly uniforms = {
    ground: { value: null as THREE.Texture | null }, signal: { value: null as THREE.Texture | null },
    corner: { value: new THREE.Vector2() }, tx: { value: new THREE.Vector2() }, wave: { value: 999 },
    night: { value: new THREE.Color() },
  };
  private mesh: THREE.Mesh | null = null;
  private readonly mast: THREE.Line;
  private readonly dot: THREE.Sprite;

  constructor(element: HTMLElement) {
    this.controls = new OrbitControls(this.camera, element);
    Object.assign(this.controls, { enableDamping: true, dampingFactor: 0.09, minDistance: 70, maxDistance: 1500, maxPolarAngle: 1.48, enabled: false });
    this.uniforms.night.value.set("#0b0c0f");
    this.mast = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0xffffff }));
    const c = document.createElement("canvas");
    c.width = c.height = 64;
    const g = c.getContext("2d")!;
    g.beginPath(); g.arc(32, 32, 27, 0, 7); g.fillStyle = "#14171b"; g.fill();
    g.beginPath(); g.arc(32, 32, 20, 0, 7); g.fillStyle = "#fff"; g.fill();
    const map = new THREE.CanvasTexture(c);
    this.dot = new THREE.Sprite(new THREE.SpriteMaterial({ map, sizeAttenuation: false, depthTest: false }));
    this.dot.scale.setScalar(0.026);
    this.scene.add(this.mast, this.dot);
  }

  /** Metres from the centre (east, south) to a height. */
  at(x: number, z: number): number {
    const c = Math.min(Math.max(Math.round(x + SCENE / 2), 0), SCENE - 1), r = Math.min(Math.max(Math.round(z + SCENE / 2), 0), SCENE - 1);
    return this.height[r * SCENE + c];
  }

  show(ground: Ground, fine: boolean): void {
    const n = fine ? 512 : 256, k = SCENE / n;
    this.height = ground.height.map((h) => h - ground.level);
    const position = new Float32Array((n + 1) ** 2 * 3), uv = new Float32Array((n + 1) ** 2 * 2);
    const index = new Uint32Array(n * n * 6);
    let q = 0;
    for (let r = 0; r <= n; r++) for (let c = 0; c <= n; c++) {
      const i = r * (n + 1) + c, x = c * k - SCENE / 2, z = r * k - SCENE / 2;
      position.set([x, this.at(x, z), z], i * 3);
      uv.set([(c * k + 0.5) / SCENE, (r * k + 0.5) / SCENE], i * 2);
      if (r < n && c < n && Math.hypot(x, z) < 530) { index.set([i, i + n + 1, i + 1, i + n + 1, i + n + 2, i + 1], q); q += 6; }
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(position, 3));
    g.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
    g.setIndex(new THREE.BufferAttribute(index.subarray(0, q), 1));
    const texture = new THREE.DataTexture(Uint8Array.from(ground.light, (v) => 255 * v), SCENE, SCENE, THREE.RedFormat);
    texture.generateMipmaps = true;
    texture.minFilter = THREE.LinearMipmapLinearFilter;
    texture.magFilter = THREE.LinearFilter;
    texture.anisotropy = 8;
    texture.needsUpdate = true;
    this.uniforms.ground.value?.dispose();
    this.uniforms.ground.value = texture;
    if (this.mesh) { this.mesh.geometry.dispose(); this.scene.remove(this.mesh); }
    this.mesh = new THREE.Mesh(g, new THREE.ShaderMaterial({ vertexShader: VERTEX, fragmentShader: FRAGMENT, uniforms: this.uniforms }));
    this.scene.add(this.mesh);
    this.controls.target.set(0, 0, 0);
  }

  /** `colours` is RGBA for the 256 x 256 window whose first pixel is at (x0, z0) metres. */
  paint(colours: Uint8Array, x0: number, z0: number): void {
    let texture = this.uniforms.signal.value as THREE.DataTexture | null;
    if (!texture) {
      texture = new THREE.DataTexture(new Uint8Array(SIZE * SIZE * 4), SIZE, SIZE, THREE.RGBAFormat);
      texture.minFilter = texture.magFilter = THREE.LinearFilter;
      this.uniforms.signal.value = texture;
    }
    (texture.image.data as Uint8Array).set(colours);
    texture.needsUpdate = true;
    this.uniforms.corner.value.set(x0, z0);
  }

  place(x: number, z: number, agl: number): void {
    this.uniforms.tx.value.set(x, z);
    const y = this.at(x, z);
    this.mast.geometry.setFromPoints([new THREE.Vector3(x, y, z), new THREE.Vector3(x, y + agl, z)]);
    this.dot.position.set(x, y + agl, z);
  }

  set wave(v: number) { this.uniforms.wave.value = v; }

  /** Walk along the view ray until it goes below the ground. */
  pick(x: number, y: number): { x: number; z: number } | null {
    const ray = new THREE.Raycaster();
    ray.setFromCamera(new THREE.Vector2(x, y), this.camera);
    const p = ray.ray.origin.clone(), step = ray.ray.direction.clone().multiplyScalar(1.5);
    for (let i = 0; i < 2200; i++) {
      p.add(step);
      if (Math.hypot(p.x, p.z) < 500 && p.y < this.at(p.x, p.z)) return { x: p.x, z: p.z };
    }
    return null;
  }

  update(width: number, height: number): void {
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    if (this.controls.enabled) this.controls.update();
    const p = this.camera.position; // stay above the ground
    if (this.height.length && Math.hypot(p.x, p.z) < 510) p.y = Math.max(p.y, this.at(p.x, p.z) + 6);
  }
}
