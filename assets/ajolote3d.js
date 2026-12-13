// Ajolote 3D (Three.js, sin internet). Ilustración propia inspirada en los ajolotes de la CDMX.
// Uso: import { crearAjolote } from "/assets/ajolote3d.js";  const a = crearAjolote(div);  a.saluda();
import * as THREE from "/assets/three.module.min.js";

const ROSA = 0xf4a6b8, ROSA_OSC = 0xec8aa4, PANZA = 0xfde2e8, BRANQ = 0xec7f9c;

function piel(color, extra) {
  return new THREE.MeshPhysicalMaterial(Object.assign({
    color, roughness: 0.62, metalness: 0, sheen: 0.35, sheenRoughness: 0.6, sheenColor: new THREE.Color(0xffffff),
  }, extra || {}));
}
function esfera(r, mat, seg) { return new THREE.Mesh(new THREE.SphereGeometry(r, seg || 48, seg || 32), mat); }

export function crearAjolote(contenedor) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  contenedor.appendChild(renderer.domElement);

  const escena = new THREE.Scene();
  const camara = new THREE.PerspectiveCamera(28, 1, 0.1, 100);
  camara.position.set(0, 2.1, 11);
  camara.lookAt(0, 1.55, 0);

  escena.add(new THREE.HemisphereLight(0xffffff, 0xf7cfd9, 1.7));
  const sol = new THREE.DirectionalLight(0xffffff, 2.2);
  sol.position.set(3, 6, 5);
  sol.castShadow = true;
  sol.shadow.mapSize.set(1024, 1024);
  sol.shadow.camera.left = -7; sol.shadow.camera.right = 7; sol.shadow.camera.top = 7; sol.shadow.camera.bottom = -4;
  sol.shadow.radius = 6;
  escena.add(sol);
  const relleno = new THREE.DirectionalLight(0xffe6ee, 0.8);
  relleno.position.set(-4, 2, 3);
  escena.add(relleno);

  const piso = new THREE.Mesh(new THREE.PlaneGeometry(20, 20), new THREE.ShadowMaterial({ opacity: 0.14 }));
  piso.rotation.x = -Math.PI / 2; piso.receiveShadow = true;
  escena.add(piso);

  const ajo = new THREE.Group();       // todo el ajolote (brinca y gira)
  escena.add(ajo);
  const mPiel = piel(ROSA), mOsc = piel(ROSA_OSC), mPanza = piel(PANZA), mBranq = piel(BRANQ);
  const sombra = (o) => { o.traverse((m) => { if (m.isMesh) { m.castShadow = true; } }); return o; };

  // ---- cuerpo
  const cuerpo = new THREE.Group(); ajo.add(cuerpo);
  const torso = esfera(1, mPiel); torso.scale.set(0.82, 0.88, 0.74); torso.position.set(0, 0.86, 0); cuerpo.add(torso);
  const panza = esfera(1, mPanza); panza.scale.set(0.56, 0.62, 0.3); panza.position.set(0, 0.82, 0.48); cuerpo.add(panza);
  for (const s of [-1, 1]) {
    const pata = esfera(1, mOsc); pata.scale.set(0.3, 0.17, 0.36); pata.position.set(s * 0.46, 0.14, 0.32); cuerpo.add(pata);
  }
  // cola: cadena de esferas que se adelgaza
  const cola = new THREE.Group(); cola.position.set(0, 0.55, -0.45); cuerpo.add(cola);
  for (let i = 0; i < 16; i++) {
    const t = i / 15;
    const b = esfera(0.36 * (1 - t) + 0.07, mOsc, 24);
    b.position.set(1.0 * Math.pow(t, 1.3), -0.3 * t + 0.25 * Math.sin(t * Math.PI), -0.85 * t);
    cola.add(b);
  }

  // ---- brazos
  function brazo(s) {
    const pivote = new THREE.Group(); pivote.position.set(s * 0.66, 1.2, 0.3);
    const b = new THREE.Mesh(new THREE.CapsuleGeometry(0.14, 0.42, 8, 16), mOsc); b.position.y = -0.3; pivote.add(b);
    const mano = esfera(0.17, mPiel); mano.position.y = -0.6; pivote.add(mano);
    for (let k = -1; k <= 1; k++) { const d = esfera(0.065, mPiel, 16); d.position.set(k * 0.09, -0.74, 0.04); pivote.add(d); }
    pivote.rotation.z = s * 0.45; pivote.rotation.x = -0.25;
    cuerpo.add(pivote);
    return pivote;
  }
  const brazoIzq = brazo(-1), brazoDer = brazo(1);

  // ---- cabeza
  const cabeza = new THREE.Group(); cabeza.position.set(0, 2.15, 0.05); ajo.add(cabeza);
  const craneo = esfera(1, mPiel, 64); craneo.scale.set(1.38, 1.02, 1.05); cabeza.add(craneo);

  const mOjo = new THREE.MeshPhysicalMaterial({ color: 0x21141c, roughness: 0.08, clearcoat: 1, clearcoatRoughness: 0.05 });
  const mBlanco = new THREE.MeshBasicMaterial({ color: 0xffffff });
  const ojos = [];
  for (const s of [-1, 1]) {
    const ojo = new THREE.Group(); ojo.position.set(s * 0.55, 0.06, 0.86);
    const globo = esfera(0.23, mOjo); globo.scale.z = 0.7; ojo.add(globo);
    const b1 = esfera(0.075, mBlanco, 16); b1.position.set(0.07, 0.08, 0.15); ojo.add(b1);
    const b2 = esfera(0.035, mBlanco, 12); b2.position.set(-0.06, -0.07, 0.16); ojo.add(b2);
    cabeza.add(ojo); ojos.push(ojo);
  }
  const mNariz = new THREE.MeshStandardMaterial({ color: 0xc8687f, roughness: 0.6 });
  for (const s of [-1, 1]) { const n = esfera(0.03, mNariz, 12); n.position.set(s * 0.1, -0.17, 1.02); cabeza.add(n); }
  const mBoca = new THREE.MeshStandardMaterial({ color: 0x7e3149, roughness: 0.5 });
  const sonrisa = new THREE.Mesh(new THREE.TorusGeometry(0.27, 0.035, 12, 48, Math.PI), mBoca);
  sonrisa.rotation.set(-0.35, 0, Math.PI); sonrisa.position.set(0, -0.24, 0.98); cabeza.add(sonrisa);
  const bocaAbierta = esfera(1, mBoca); bocaAbierta.scale.set(0.27, 0.17, 0.08); bocaAbierta.position.set(0, -0.36, 0.96);
  bocaAbierta.visible = false; cabeza.add(bocaAbierta);
  const mCachete = new THREE.MeshBasicMaterial({ color: 0xef7b98, transparent: true, opacity: 0.45, depthWrite: false });
  for (const s of [-1, 1]) {
    const c = new THREE.Mesh(new THREE.CircleGeometry(0.19, 32), mCachete);
    c.position.set(s * 0.92, -0.24, 0.72); c.lookAt(s * 3, -0.6, 3); c.scale.y = 0.6; cabeza.add(c);
  }

  // ---- branquias: hojitas con orilla de bolitas
  const branquias = [];
  for (const s of [-1, 1]) {
    for (let i = 0; i < 3; i++) {
      const piv = new THREE.Group(); piv.position.set(s * 1.12, 0.5 - i * 0.42, -0.15);
      const hoja = esfera(1, mBranq, 32); hoja.scale.set(0.5, 0.15, 0.1); hoja.position.x = s * 0.45; piv.add(hoja);
      for (let k = 0; k < 6; k++) {
        const f = esfera(0.085, mBranq, 16);
        const u = (k + 0.5) / 6;
        f.position.set(s * (0.1 + 0.75 * u), 0.12 * Math.sin(Math.PI * u) + 0.02, 0);
        piv.add(f);
      }
      piv.rotation.z = s * (0.65 - i * 0.55);
      piv.userData = { base: piv.rotation.z, s, i };
      cabeza.add(piv); branquias.push(piv);
    }
  }

  // ---- florecita
  const flor = new THREE.Group(); flor.position.set(0.7, 0.86, 0.45); flor.rotation.set(0.5, 0.3, -0.3); cabeza.add(flor);
  const mPetalo = piel(0xe4007c, { sheen: 0.4 });
  for (let k = 0; k < 5; k++) {
    const a = (k / 5) * Math.PI * 2, p = esfera(0.13, mPetalo, 20);
    p.scale.z = 0.5; p.position.set(Math.cos(a) * 0.15, Math.sin(a) * 0.15, 0); flor.add(p);
  }
  const centro = esfera(0.09, piel(0xf6b40e), 16); centro.position.z = 0.04; flor.add(centro);
  const hojita = esfera(1, piel(0x00a99d), 16); hojita.scale.set(0.16, 0.07, 0.04); hojita.position.set(0.28, -0.12, -0.02); hojita.rotation.z = -0.5; flor.add(hojita);

  // ---- corazón 3D (aparece al hacer corazón)
  const forma = new THREE.Shape();
  forma.moveTo(0, -0.55);
  forma.bezierCurveTo(-0.15, -0.4, -0.65, -0.05, -0.62, 0.25);
  forma.bezierCurveTo(-0.6, 0.55, -0.2, 0.68, 0, 0.38);
  forma.bezierCurveTo(0.2, 0.68, 0.6, 0.55, 0.62, 0.25);
  forma.bezierCurveTo(0.65, -0.05, 0.15, -0.4, 0, -0.55);
  const geoCor = new THREE.ExtrudeGeometry(forma, { depth: 0.22, bevelEnabled: true, bevelThickness: 0.12, bevelSize: 0.1, bevelSegments: 8, curveSegments: 32 });
  geoCor.center();
  const corazon3d = new THREE.Mesh(geoCor, new THREE.MeshPhysicalMaterial({ color: 0xe4007c, roughness: 0.25, clearcoat: 1, clearcoatRoughness: 0.1, sheen: 0.3 }));
  corazon3d.position.set(0, 1.2, 1.25); corazon3d.scale.setScalar(0.001); corazon3d.visible = false;
  escena.add(corazon3d);

  sombra(ajo);

  // ---- tamaño
  function ajustar() {
    const w = contenedor.clientWidth, h = contenedor.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camara.aspect = w / h; camara.updateProjectionMatrix();
  }
  new ResizeObserver(ajustar).observe(contenedor); ajustar();

  // ---- animación
  let saludoDesde = -99, corazonDesde = -99, proxParpadeo = 2;
  const reloj = new THREE.Clock();
  function cuadro() {
    const t = reloj.getElapsedTime();
    const fs = t - saludoDesde, saludando = fs < 3;
    const fc = t - corazonDesde, enamorado = fc < 3.6;

    // respira y mira alrededor
    const resp = Math.sin(t * 2.0);
    torso.scale.y = 0.88 + 0.015 * resp;
    cabeza.position.y = 2.15 + 0.035 * resp;
    cabeza.rotation.z = 0.05 * Math.sin(t * 0.7);
    ajo.rotation.y = (saludando || enamorado) ? ajo.rotation.y * 0.85 : 0.28 * Math.sin(t * 0.45);

    // branquias se mecen
    for (const b of branquias) {
      const { base, s, i } = b.userData;
      b.rotation.z = base + s * 0.09 * Math.sin(t * 2.4 + i * 0.8) + (saludando ? s * 0.15 * Math.sin(fs * 14) : 0);
    }
    cola.rotation.y = 0.18 * Math.sin(t * 1.6);

    // parpadeo (con corazón: ojitos felices entrecerrados)
    if (enamorado) {
      ojos.forEach((o) => (o.scale.y = 0.35));
    } else if (t > proxParpadeo) {
      const k = (t - proxParpadeo) / 0.14;
      const e = k < 1 ? 1 - Math.sin(k * Math.PI) * 0.92 : 1;
      ojos.forEach((o) => (o.scale.y = e));
      if (k >= 1) proxParpadeo = t + 2.5 + Math.random() * 3;
    } else {
      ojos.forEach((o) => (o.scale.y = 1));
    }

    // corazón: manitas juntas al frente + corazón 3D que late y sube
    if (enamorado) {
      const k = Math.min(1, fc / 0.35);
      brazoDer.rotation.z = 0.45 + (-0.6 - 0.45) * k; brazoDer.rotation.x = -0.25 - 0.85 * k;
      brazoIzq.rotation.z = -0.45 + (0.6 + 0.45) * k; brazoIzq.rotation.x = -0.25 - 0.85 * k;
      ajo.position.y = 0.08 * Math.abs(Math.sin(fc * 6));
      cabeza.rotation.z = 0.12 * Math.sin(fc * 3);
      bocaAbierta.visible = true; sonrisa.visible = false;
      corazon3d.visible = true;
      const pop = fc < 0.5 ? (1 - Math.cos(fc / 0.5 * Math.PI)) / 2 * 1.15 : 1 + 0.12 * Math.sin(fc * 10);
      const sale = fc > 3.0 ? 1 - (fc - 3.0) / 0.6 : 1;
      corazon3d.scale.setScalar(Math.max(0.001, pop * sale * (0.6 + 0.1 * Math.min(fc, 2))));
      corazon3d.position.y = 1.2 + 0.18 * Math.min(fc, 2.5);
      corazon3d.rotation.y = 0.5 * Math.sin(fc * 2.5);
    } else if (saludando) {
      corazon3d.visible = false;
      brazoDer.rotation.x = brazoIzq.rotation.x = -0.25;
      ajo.position.y = Math.max(0, Math.sin(Math.min(fs, 0.6) / 0.6 * Math.PI)) * 0.55;
      const sube = Math.min(1, fs / 0.25), baja = fs > 2.6 ? (fs - 2.6) / 0.4 : 0;
      const alto = 2.5 * sube * (1 - baja) + 0.45 * (1 - sube + baja * sube);
      brazoDer.rotation.z = alto + (fs < 2.6 ? 0.35 * Math.sin(fs * 16) : 0);
      brazoIzq.rotation.z = -0.45 - 0.15 * Math.sin(fs * 8);
      bocaAbierta.visible = true; sonrisa.visible = false;
    } else {
      corazon3d.visible = false;
      brazoDer.rotation.x = brazoIzq.rotation.x = -0.25;
      ajo.position.y = 0;
      brazoDer.rotation.z = 0.45 + 0.05 * Math.sin(t * 1.3);
      brazoIzq.rotation.z = -0.45 - 0.05 * Math.sin(t * 1.3);
      bocaAbierta.visible = false; sonrisa.visible = true;
    }

    renderer.render(escena, camara);
    requestAnimationFrame(cuadro);
  }
  requestAnimationFrame(cuadro);

  return {
    saluda() { saludoDesde = reloj.getElapsedTime(); },
    corazon() { corazonDesde = reloj.getElapsedTime(); saludoDesde = -99; },
  };
}
