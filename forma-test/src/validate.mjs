// `npx gltf-validator` has no CLI entry point (the npm package is a library),
// so this thin wrapper runs the official Khronos validator on each GLB given.
import fs from "node:fs";
import path from "node:path";
import validator from "gltf-validator";

let failed = 0;
for (const f of process.argv.slice(2)) {
  const data = new Uint8Array(fs.readFileSync(f));
  const r = await validator.validateBytes(data, { uri: path.basename(f), maxIssues: 200 });
  const i = r.issues;
  console.log(`${path.basename(f)}: errors=${i.numErrors} warnings=${i.numWarnings} infos=${i.numInfos} hints=${i.numHints}` +
    ` | tris=${r.info?.totalTriangleCount} draws=${r.info?.drawCallCount} materials=${r.info?.materialCount} textures=${r.info?.textureCount ?? "?"}`);
  for (const m of i.messages.filter(m => m.severity <= 1).slice(0, 15))
    console.log(`   [${m.severity === 0 ? "ERR" : "WARN"}] ${m.code} ${m.pointer ?? ""} ${m.message}`);
  if (i.numErrors) failed++;
}
process.exit(failed ? 1 : 0);
