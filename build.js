import fs from 'fs';

const files = ['fft.js', 'presets.js', 'vectorizer.js', 'app.js'];
let out = '(function() {\n"use strict";\n';

for (const f of files) {
  let c = fs.readFileSync(f, 'utf8');
  c = c.replace(/import\s+\{[\s\S]*?\}\s+from\s+['"][^'"]+['"];?/g, '');
  c = c.replace(/export\s+(const|function)\s+/g, '$1 ');
  out += `\n// === ${f} ===\n` + c + '\n';
}

out += '\n})();\n';
fs.writeFileSync('bundle.js', out, 'utf8');
console.log('Bundled successfully into bundle.js (' + out.length + ' bytes)');
