/** Resolve class constructor defaults and explicit model arguments. */

import { bindArgs, Unsup } from './arguments'
import type { Stmt } from './lexer'
import { isConstant, Parser, type Expr } from './parser'
import { parameters } from './statements'

export interface ConstructorParameters {
  defaults: Map<string, Expr>
  simple: boolean
}

export function readConstructorParameters(
  header: Stmt, code: string, resolve: (name: string) => Expr | undefined,
): ConstructorParameters {
  const args = parameters(header)?.slice(1) ?? []
  const defaults = new Map<string, Expr>()
  for (const arg of args) {
    if (arg[0]?.kind !== 'name') continue
    const name = arg[0].text
    const equal = arg.findIndex((t) => t.kind === 'op' && t.text === '=')
    const value = equal < 0 ? undefined : new Parser(arg.slice(equal + 1), code, resolve).parseWhole()
    defaults.set(name, value && isConstant(value) ? value : {
      k: 'bad', line: header.line, text: name,
      reason: `Constructor parameter "${name}" needs a static literal or arithmetic default, or an explicit instantiation argument.`,
    })
  }
  return { defaults, simple: args.length === defaults.size }
}

export function bindConstructor(
  name: string, constructor: ConstructorParameters | undefined, call?: Extract<Expr, { k: 'call' }>,
): Map<string, Expr> {
  const values = new Map(constructor?.defaults)
  if (!call) return values
  if (constructor?.simple === false)
    throw new Unsup('Instantiation overrides require a simple constructor signature.')
  const bound = bindArgs(call, { sig: [...values.keys()] }, name)
  for (const [argument, value] of bound.m) {
    if (!values.has(argument)) throw new Unsup(`Unknown constructor argument "${argument}".`)
    if (!isConstant(value)) throw new Unsup(`Constructor argument "${argument}" must be a static literal or arithmetic expression.`)
    values.set(argument, value)
  }
  for (const [argument, value] of values) {
    if (value.k === 'bad') throw new Unsup(`Constructor argument "${argument}" needs a static value.`)
  }
  return values
}
