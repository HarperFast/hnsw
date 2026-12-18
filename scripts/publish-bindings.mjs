/**
 * Publishes each binding in `artifacts/<target>/hnsw-plane.node` as a platform-specific
 * npm package (@harperfast/hnsw-<target>), mirroring @harperfast/rocksdb-js.
 *
 * Authenticates through npm trusted publishing (GitHub Actions OIDC), so it takes no token.
 *
 * Required environment variables:
 * - TAG: dist-tag (`latest` or `next`)
 */
import { execFileSync } from 'node:child_process';
import { copyFileSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = fileURLToPath(dirname(import.meta.url));
const packageJson = JSON.parse(readFileSync(resolve(__dirname, '..', 'package.json'), 'utf8'));
const tag = process.env.TAG || 'latest';
const artifactsDir = resolve(__dirname, '..', 'artifacts');
const bindingFilename = 'hnsw-plane.node';
const bindings = {};

function publishedVersions(name) {
	const versions = JSON.parse(execFileSync('npm', ['view', name, 'versions', '--json'], { encoding: 'utf8' }));
	return Array.isArray(versions) ? versions : [versions];
}

for (const target of readdirSync(artifactsDir)) {
	const binding = join(artifactsDir, target, bindingFilename);
	try {
		if (statSync(binding).isFile()) bindings[target] = binding;
	} catch {
		// not a binding dir
	}
}

// every optionalDependency must have a matching artifact, or the publish is incomplete
for (const dep of Object.keys(packageJson.optionalDependencies)) {
	const target = dep.replace(`${packageJson.name}-`, '');
	if (!bindings[target]) throw new Error(`Binding for ${dep} not found in artifacts`);
	if (packageJson.optionalDependencies[dep] !== packageJson.version) {
		throw new Error(`${dep} is pinned to ${packageJson.optionalDependencies[dep]}, not ${packageJson.version}`);
	}
}

for (const [target, binding] of Object.entries(bindings)) {
	const [platform, arch, libc] = target.split('-');
	const packageName = `${packageJson.name}-${target}`;
	// re-running this workflow run's failed jobs republishes the same artifacts
	if (publishedVersions(packageName).includes(packageJson.version)) {
		console.log(`Skipping ${packageName}@${packageJson.version}: already published`);
		continue;
	}
	const pkgInfo = {
		name: packageName,
		version: packageJson.version,
		description: `${target} binding for ${packageJson.name}`,
		license: packageJson.license,
		repository: packageJson.repository,
		main: `./${bindingFilename}`,
		exports: { '.': `./${bindingFilename}` },
		files: [bindingFilename],
		preferUnplugged: true,
		engines: packageJson.engines,
		os: [platform],
		cpu: [arch],
		libc: libc ? [libc] : undefined,
	};
	const tmpDir = join(tmpdir(), `hnsw-${target}-${packageJson.version}`);
	mkdirSync(tmpDir, { recursive: true });
	copyFileSync(binding, join(tmpDir, bindingFilename));
	writeFileSync(join(tmpDir, 'README.md'), `# ${packageName}\n\n${target} binding for [${packageJson.name}](https://npmjs.com/package/${packageJson.name}).\n`);
	writeFileSync(join(tmpDir, 'package.json'), JSON.stringify(pkgInfo, null, 2) + '\n');
	console.log(`Publishing ${packageName}@${packageJson.version} (${tag})`);
	execFileSync('npm', ['publish', '--provenance', '--access', 'public', '--tag', tag], { cwd: tmpDir, stdio: 'inherit' });
}
console.log('All bindings published');
