import { readFileSync, readdirSync } from 'node:fs'
import { posix as path } from 'node:path'
import { fileURLToPath } from 'node:url'
import globals from 'globals'
import tseslint from 'typescript-eslint'

const root = new URL('../', import.meta.url)
const extensions = ['.ts', '.tsx', '.js', '.jsx', '.mts', '.cts', '.mjs', '.cjs']
const browserGlobals = new Set(
  Object.keys(globals.browser).filter((name) => !Object.hasOwn(globals.nodeBuiltin, name)),
)

function sourceFiles(directory) {
  return readdirSync(new URL(directory + '/', root), { withFileTypes: true })
    .flatMap((entry) => {
      const file = path.join(directory, entry.name)
      if (entry.isDirectory()) return sourceFiles(file)
      return extensions.includes(path.extname(file)) && !/\.d\.[cm]?ts$/.test(file) ? [file] : []
    })
}

function localTarget(file, specifier) {
  if (specifier.startsWith('@/')) return path.join('src', specifier.slice(2))
  if (specifier.startsWith('.')) return path.join(path.dirname(file), specifier)
  if (specifier.startsWith('/')) return specifier.slice(1)
}

function resolveModule(target, files) {
  if (!target || target.includes('?')) return
  const extension = path.extname(target)
  const tsExtensions = { '.js': ['.ts', '.tsx'], '.jsx': ['.tsx'], '.mjs': ['.mts'], '.cjs': ['.cts'] }
  const substitutions = (tsExtensions[extension] ?? [])
    .map((replacement) => target.slice(0, -extension.length) + replacement)
  return [target, ...substitutions, ...extensions.map((ext) => target + ext),
    ...extensions.map((ext) => path.join(target, 'index' + ext))]
    .find((candidate) => files.has(candidate))
}

function hasRuntimeEdge(node) {
  if (node.importKind === 'type' || node.exportKind === 'type') return false
  // Empty import/export braces and export * still load the target module.
  return !node.specifiers?.length || node.specifiers.some(
    (specifier) => specifier.importKind !== 'type' && specifier.exportKind !== 'type',
  )
}

function checkBrowserGlobals({ ast, scopeManager, visitorKeys }, report) {
  const unresolvedValues = new Set(scopeManager.globalScope.through
    .filter((reference) => reference.isValueReference)
    .map((reference) => reference.identifier))

  for (const identifier of unresolvedValues) {
    if (browserGlobals.has(identifier.name)) report(identifier, `browser global ${identifier.name}`)
  }

  function visit(node) {
    if (!node) return
    if (node.type === 'MemberExpression' && node.object.name === 'globalThis' && unresolvedValues.has(node.object)) {
      const name = node.computed ? node.property.value : node.property.name
      if (browserGlobals.has(name)) report(node, `browser global globalThis.${name}`)
    }
    for (const key of visitorKeys[node.type] ?? []) {
      const child = node[key]
      if (Array.isArray(child)) child.forEach(visit)
      else visit(child)
    }
  }
  visit(ast)
}

function checkCycles(graph, problems) {
  const visited = new Set()
  const active = new Set()
  const chain = []

  function visit(file) {
    if (active.has(file)) {
      problems.push(`Circular value import: ${[...chain.slice(chain.indexOf(file)), file].join(' -> ')}`)
      return
    }
    if (visited.has(file)) return

    visited.add(file)
    active.add(file)
    chain.push(file)
    for (const dependency of graph.get(file)) visit(dependency)
    chain.pop()
    active.delete(file)
  }

  for (const file of graph.keys()) visit(file)
}

const files = new Set([...sourceFiles('src'), ...sourceFiles('extension/src')].sort())
const graph = new Map()
const problems = []

for (const file of files) {
  const url = new URL(file, root)
  const parsed = tseslint.parser.parseForESLint(readFileSync(url, 'utf8'), {
    filePath: fileURLToPath(url),
    sourceType: 'module',
    range: true,
    loc: true,
  })
  const dependencies = new Set()
  graph.set(file, dependencies)
  const inEngine = file.startsWith('src/engine/')
  const report = (node, problem) => problems.push(`${file}:${node.loc.start.line}: engine uses ${problem}`)

  for (const node of parsed.ast.body) {
    if (!node.source || !['ImportDeclaration', 'ExportNamedDeclaration', 'ExportAllDeclaration'].includes(node.type)) continue
    const specifier = node.source.value
    const target = localTarget(file, specifier)
    if (inEngine && (/^(?:react|react-dom|three|extension)(?:\/|$)/.test(specifier) ||
      /^(?:src\/(?:ui|presets)|extension)(?:\/|$)/.test(target ?? ''))) {
      report(node, `restricted import ${JSON.stringify(specifier)}`)
    }
    const resolved = resolveModule(target, files)
    if (resolved && hasRuntimeEdge(node)) dependencies.add(resolved)
  }
  if (inEngine) checkBrowserGlobals(parsed, report)
}

checkCycles(graph, problems)
if (problems.length) {
  console.error(problems.join('\n'))
  process.exitCode = 1
} else {
  console.log(`Architecture check passed for ${files.size} modules.`)
}
