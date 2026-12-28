// One 256 x 256 m terrain as a block of ground in the dark, with one or two pictures on it.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { Marker } from "./marker";
import { SIZE } from "./terrain";

const HALF = (SIZE - 1) / 2, WALL = 30;
const VERTEX = `varying vec2 vP;
void main() { vP = position.xz; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;
// rule 0: fade from a to b. rule 1: a left of a line on the screen, b right of it. rule 2: b behind a turning beam
const FRAGMENT = `uniform sampler2D ground; uniform sampler2D a; uniform sampler2D b; uniform int rule; uniform float amount; uniform vec2 tx;
varying vec2 vP;
void main() {
  vec2 w = (vP + ${SIZE / 2}.0) / ${SIZE}.0;
  float light = texture2D(ground, w).r;
  vec2 d = vP - tx;
  float turn = mod(atan(d.x, -d.y) + 6.2831853, 6.2831853);
  float k = rule == 0 ? amount : rule == 1 ? step(amount, gl_FragCoord.x) : step(turn, amount);
  vec4 s = mix(texture2D(a, w), texture2D(b, w), k);
  vec3 colour = vec3(0.86, 0.845, 0.82) * light;
  colour = mix(colour, s.rgb / max(s.a, 0.001) * (0.4 + 0.72 * light), 0.9 * s.a);
  if (rule == 2 && amount < 6.28) {
    float behind = amount - turn;
    colour += vec3(0.95, 0.87, 0.3) * 0.75 * step(0.0, behind) * exp(-behind * 14.0);
  }
  gl_FragColor = vec4(colour, 1.0);
}`;
const WALL_VERTEX = `attribute vec2 look; varying vec2 vL;
void main() { vL = look; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;
const WALL_FRAGMENT = `varying vec2 vL;
void main() { gl_FragColor = vec4(mix(vec3(0.043, 0.047, 0.059), vec3(0.36, 0.35, 0.335) * vL.y, pow(1.0 - vL.x, 1.6)), 1.0); }`;

export class BlockView {
  readonly camera = new THREE.PerspectiveCamera(34, 1, 5, 4000);
  readonly controls: OrbitControls;
  /** Moves the block to the right, as a share of the width. */
  shift = 0;
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene = new THREE.Scene();
  private readonly marker: Marker;
  private readonly uniforms = {
    ground: { value: null as THREE.Texture | null }, a: { value: BlockView.empty() }, b: { value: BlockView.empty() },
    rule: { value: 0 }, amount: { value: 1 }, tx: { value: new THREE.Vector2() },
  };
  private meshes: THREE.Mesh[] = [];
  private height: Float32Array = new Float32Array(0);
  private middle = 0;

  constructor(private readonly canvas: HTMLCanvasElement, element: HTMLElement) {
    THREE.ColorManagement.enabled = false; // all colours here are display colours already
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    this.renderer.setClearColor(0x0b0c0f);
    this.renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
    this.marker = new Marker(this.scene);
    this.controls = new OrbitControls(this.camera, element);
    Object.assign(this.controls, { enableDamping: true, dampingFactor: 0.09, enablePan: false, minDistance: 200, maxDistance: 1400, maxPolarAngle: 1.45 });
  }

  private static empty(): THREE.DataTexture {
    const t = new THREE.DataTexture(new Uint8Array(SIZE * SIZE * 4), SIZE, SIZE, THREE.RGBAFormat);
    t.minFilter = t.magFilter = THREE.LinearFilter;
    t.needsUpdate = true;
    return t;
  }

  /** Look at the whole block from an angle (radians). */
  look(turn: number, up = 0.78): void {
    const aspect = this.canvas.clientWidth / Math.max(this.canvas.clientHeight, 1);
    const d = 198 / (Math.tan((this.camera.fov * Math.PI) / 360) * Math.min(aspect * (1 - this.shift), 1.05));
    this.camera.position.set(Math.sin(turn) * Math.cos(up) * d, Math.sin(up) * d, Math.cos(turn) * Math.cos(up) * d);
    this.camera.lookAt(0, 0, 0);
  }

  at(x: number, z: number): number {
    const c = Math.min(Math.max(Math.round(x + HALF), 0), SIZE - 1), r = Math.min(Math.max(Math.round(z + HALF), 0), SIZE - 1);
    return this.height[r * SIZE + c] - this.middle;
  }

  show(height: Float32Array, light: Float32Array): void {
    this.height = height;
    let low = Infinity, high = -Infinity;
    for (const v of height) { low = Math.min(low, v); high = Math.max(high, v); }
    this.middle = (low + high) / 2;
    const top = new THREE.BufferGeometry();
    const position = new Float32Array(SIZE * SIZE * 3), index = new Uint32Array((SIZE - 1) ** 2 * 6);
    let q = 0;
    for (let r = 0; r < SIZE; r++) for (let c = 0; c < SIZE; c++) {
      const i = r * SIZE + c;
      position.set([c - HALF, height[i] - this.middle, r - HALF], i * 3);
      if (r < SIZE - 1 && c < SIZE - 1) { index.set([i, i + SIZE, i + 1, i + SIZE, i + SIZE + 1, i + 1], q); q += 6; }
    }
    top.setAttribute("position", new THREE.BufferAttribute(position, 3));
    top.setIndex(new THREE.BufferAttribute(index, 1));
    const texture = new THREE.DataTexture(Uint8Array.from(light, (v) => 255 * v), SIZE, SIZE, THREE.RedFormat);
    texture.minFilter = texture.magFilter = THREE.LinearFilter;
    texture.needsUpdate = true;
    this.uniforms.ground.value?.dispose();
    this.uniforms.ground.value = texture;
    for (const m of this.meshes) { m.geometry.dispose(); this.scene.remove(m); }
    this.meshes = [
      new THREE.Mesh(top, new THREE.ShaderMaterial({ vertexShader: VERTEX, fragmentShader: FRAGMENT, uniforms: this.uniforms })),
      new THREE.Mesh(this.walls(low - this.middle - WALL), new THREE.ShaderMaterial({ vertexShader: WALL_VERTEX, fragmentShader: WALL_FRAGMENT, side: THREE.DoubleSide })),
    ];
    this.scene.add(...this.meshes);
  }

  /** Four sides of the block. They fade into the dark. */
  private walls(base: number): THREE.BufferGeometry {
    const position: number[] = [], look: number[] = [], index: number[] = [];
    const sides: [(k: number) => [number, number], number][] = [
      [(k) => [k, -HALF], 0.7], [(k) => [k, HALF], 0.62], [(k) => [-HALF, k], 1], [(k) => [HALF, k], 0.42],
    ];
    for (const [edge, shade] of sides) {
      for (let k = 0; k < SIZE; k++) {
        const [x, z] = edge(k - HALF), n = position.length / 3;
        position.push(x, this.at(x, z), z, x, base, z);
        look.push(0, shade, 1, shade);
        if (k < SIZE - 1) index.push(n, n + 1, n + 2, n + 1, n + 3, n + 2);
      }
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(position, 3));
    g.setAttribute("look", new THREE.Float32BufferAttribute(look, 2));
    g.setIndex(index);
    return g;
  }

  paint(slot: "a" | "b", colours: Uint8Array): void {
    const texture = this.uniforms[slot].value;
    (texture.image.data as Uint8Array).set(colours);
    texture.needsUpdate = true;
  }

  /** The picture that is on top now becomes the old one. */
  turnPage(next: Uint8Array): void {
    this.paint("a", this.uniforms.b.value.image.data as Uint8Array);
    this.paint("b", next);
  }

  /** How the two pictures share the ground. See the shader. */
  mix(rule: "fade" | "split" | "beam", amount: number): void {
    this.uniforms.rule.value = rule === "fade" ? 0 : rule === "split" ? 1 : 2;
    this.uniforms.amount.value = rule === "split" ? amount * this.canvas.width : amount;
  }

  place(row: number, col: number, agl: number): void {
    const x = col - HALF, z = row - HALF;
    this.uniforms.tx.value.set(x, z);
    this.marker.place(x, this.at(x, z), z, agl);
  }

  /** Map position to screen position (0..1). */
  project(row: number, col: number): { x: number; y: number } {
    const p = new THREE.Vector3(col - HALF, this.at(col - HALF, row - HALF) + 1, row - HALF).project(this.camera);
    return { x: (p.x + 1) / 2, y: (1 - p.y) / 2 };
  }

  /** Screen position (0..1) to map position, or null outside the block. */
  pick(x: number, y: number): { row: number; col: number } | null {
    const ray = new THREE.Raycaster();
    ray.setFromCamera(new THREE.Vector2(2 * x - 1, 1 - 2 * y), this.camera);
    const p = ray.ray.origin.clone().addScaledVector(ray.ray.direction, 60);
    for (let i = 0; i < 1500; i++) {
      p.add(ray.ray.direction);
      if (Math.abs(p.x) <= HALF && Math.abs(p.z) <= HALF && p.y < this.at(p.x, p.z)) return { row: p.z + HALF, col: p.x + HALF };
    }
    return null;
  }

  render(): void {
    const w = this.canvas.clientWidth, h = this.canvas.clientHeight;
    if (!w || !h || !this.height.length) return;
    const ratio = Math.min(devicePixelRatio, 2);
    if (this.canvas.width !== Math.floor(w * ratio) || this.canvas.height !== Math.floor(h * ratio)) {
      this.renderer.setPixelRatio(ratio);
      this.renderer.setSize(w, h, false);
      this.camera.aspect = w / h;
    }
    if (this.shift) this.camera.setViewOffset(w, h, (-w * this.shift) / 2, 0, w, h);
    else this.camera.clearViewOffset();
    this.camera.updateProjectionMatrix();
    if (this.controls.enabled) this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}
