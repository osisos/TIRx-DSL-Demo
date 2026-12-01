"""GDB helper commands and pretty-printers for TileLang / TVM C++ AST debugging.

Loaded automatically by `.vscode/launch.json` via `-exec source .vscode/tvm_gdb.py`.

Usage in VS Code Debug Console (when stopped at a C++ breakpoint):
    -exec ptvm op
    -exec ptvm buffer
    -exec ptvm collector.infer_list_stmt_[0]
    -exec ptree f
"""

import re
import sys
from pathlib import Path

import gdb


class PrintTVMCommand(gdb.Command):
    """Print a TVM ObjectRef through GDB output, not inferior stderr."""

    def __init__(self):
        super().__init__("ptvm", gdb.COMMAND_DATA, gdb.COMPLETE_EXPRESSION)

    def invoke(self, arg: str, from_tty: bool) -> None:
        expr = arg.strip()
        if not expr:
            gdb.write("Usage: ptvm <ObjectRef_expr>\n")
            return
        try:
            # Dump writes to the inferior's stderr, which cppdbg may route to
            # a separate terminal. Return the text and emit it via GDB instead.
            value = gdb.parse_and_eval(f"tvm::RedirectedReprPrinterMethod({expr})")
            # This workspace uses GCC/libstdc++ with the C++11 string ABI.
            length = int(value["_M_string_length"])
            output = value["_M_dataplus"]["_M_p"].string(length=length)
            gdb.write(output + "\n")
        except gdb.error as exc:
            gdb.write(f"[ptvm] printing {expr} failed: {exc}\n")


class TVMTree:
    """Read actual IR children from inferior memory (not parsed TVMScript).

    Targets this workspace's TVM-FFI ABI. Metadata, buffer definitions and
    type annotations are omitted to keep the statement/expression tree clear.
    """

    fields = ('body', 'block', 'seq', 'init', 'condition', 'then_case',
              'else_case', 'min', 'extent', 'value', 'a', 'b', 'args',
              'indices', 'predicate', 'true_value', 'false_value',
              'base', 'stride', 'vectors', 'source')

    def __init__(self):
        self.types = {}
        self.lines = []
        self.count = 0

    def pointer(self, value):
        typ = value.type.strip_typedefs()
        if typ.code in (gdb.TYPE_CODE_REF, gdb.TYPE_CODE_RVALUE_REF):
            value = value.referenced_value()
            typ = value.type.strip_typedefs()
        if typ.code == gdb.TYPE_CODE_PTR:
            return value
        if str(typ).endswith('Node'):
            return value.address
        return value['data_']['data_']

    def describe(self, ptr):
        # A polymorphic LayoutNode can have a vptr before its ffi::Object base.
        # Cast through the C++ base so GDB applies the correct adjustment.
        ptr = ptr.cast(gdb.lookup_type('tvm::ffi::Object').pointer())
        raw = ptr.cast(gdb.lookup_type('TVMFFIObject').pointer()).dereference()
        index = int(raw['type_index'])
        if index not in self.types:
            info = gdb.parse_and_eval(f'(const TVMFFITypeInfo*)TVMFFIGetTypeInfo({index})').dereference()
            key = info['type_key']['data'].string(length=int(info['type_key']['size']))
            typ = None
            name = key.rsplit('.', 1)[-1]
            candidates = ['tvm::ffi::ArrayObj'] if key == 'ffi.Array' else [
                f'tvm::tirx::{name}Node', f'tvm::{name}Node']
            for candidate in candidates:
                try:
                    typ = gdb.lookup_type(candidate)
                    break
                except gdb.error:
                    pass
            self.types[index] = (key, typ)
        key, typ = self.types[index]
        return key, ptr.cast(typ.pointer()).dereference() if typ else None

    def text(self, value):
        cell = value['data_']['data_']
        if int(cell['type_index']) < 64:
            return cell['v_bytes'].address.cast(gdb.lookup_type('char').pointer()).string(
                length=int(cell['small_str_len']))
        address = cell['v_obj'].cast(gdb.lookup_type('char').pointer())
        address += gdb.lookup_type('TVMFFIObject').sizeof
        obj = address.cast(gdb.lookup_type('TVMFFIByteArray').pointer()).dereference()
        return obj['data'].string(length=int(obj['size']))

    def summary(self, name, node):
        if name in ('SBlock',):
            return self.text(node['name_hint'])
        if name in ('Var', 'SizeVar', 'Buffer', 'Op'):
            return self.text(node['name_hint'] if name in ('Var', 'SizeVar') else node['name'])
        field = {'For': 'loop_var', 'Call': 'op',
                 'BufferLoad': 'buffer', 'BufferStore': 'buffer'}.get(name)
        if field:
            key, child = self.describe(self.pointer(node[field]))
            return self.summary(key.rsplit('.', 1)[-1], child) if child is not None else key
        if name == 'AttrStmt':
            return self.text(node['attr_key'])
        return ''

    def visit(self, value, edge='', prefix='', last=True, depth=0, ancestors=()):
        if self.count >= 1200:
            return
        ptr = self.pointer(value)
        if not int(ptr):
            return
        key, node = self.describe(ptr)
        name = key.rsplit('.', 1)[-1]
        label = (edge + ': ' if edge else '') + name
        if name in ('IntImm', 'FloatImm') and node is not None:
            label += ' ' + str(node['value'])
        if node is not None:
            try:
                detail = self.summary(name, node)
                if detail:
                    label += ' ' + detail
            except (gdb.error, KeyError, TypeError):
                pass
        self.lines.append(prefix + (('└─ ' if last else '├─ ') if depth else '') + label)
        self.count += 1
        if int(ptr) in ancestors:
            self.lines[-1] += ' [cycle]'
            return
        if depth >= 40:
            self.lines[-1] += ' [depth limit]'
            return
        children = []
        if key == 'ffi.Array' and node is not None:
            size = int(node['size'])
            items = node['data'].cast(gdb.lookup_type('TVMFFIAny').pointer())
            for i in range(min(size, 1200)):
                item = items[i]
                # TVM-FFI object type indices start at 64.
                if int(item['type_index']) >= 64 and int(item['v_obj']):
                    children.append((f'[{i}]', item['v_obj']))
        elif node is not None and name not in ('Var', 'SizeVar', 'Buffer', 'Op'):
            for field in self.fields:
                try:
                    child = node[field]
                    child_ptr = self.pointer(child)
                    if int(child_ptr):
                        children.append((field, child_ptr))
                except (gdb.error, KeyError, TypeError):
                    pass
        child_prefix = prefix + (('   ' if last else '│  ') if depth else '')
        for i, (field, child) in enumerate(children):
            self.visit(child, field, child_prefix, i == len(children)-1,
                       depth+1, ancestors+(int(ptr),))


class PrintTVMTreeCommand(gdb.Command):
    """ptree EXPR: print the actual statement/expression node tree."""

    def __init__(self):
        super().__init__('ptree', gdb.COMMAND_DATA, gdb.COMPLETE_EXPRESSION)

    def invoke(self, arg, from_tty):
        if not arg.strip():
            gdb.write('Usage: ptree <ObjectRef_or_node_pointer>\n')
            return
        tree = TVMTree()
        try:
            try:
                value = gdb.parse_and_eval(arg)
            except gdb.error:
                # libstdc++ vector operator[] may be inlined out.
                match = re.fullmatch(r"(.+)\[(\d+)\]", arg.strip())
                if not match:
                    raise
                vector = gdb.parse_and_eval(match[1])
                start = vector['_M_impl']['_M_start']
                end = vector['_M_impl']['_M_finish']
                index = int(match[2])
                if not 0 <= index < int(end - start):
                    raise gdb.GdbError('vector index out of bounds')
                value = start[index]
            tree.visit(value)
            gdb.write('\n'.join(tree.lines) + '\n')
            if tree.count >= 1200:
                gdb.write('[ptree] truncated at 1200 nodes\n')
        except (gdb.error, KeyError, TypeError) as exc:
            gdb.write('\n'.join(tree.lines) + f'\n[ptree] {exc}\n')


class TVMVariableResolver(TVMTree):
    """Read the concrete allocator type from the object's deleter, without inferior calls."""

    builtins = {
        65: ('String', 'tvm::ffi::StringObj'),
        66: ('Bytes', 'tvm::ffi::BytesObj'),
        71: ('ffi.Array', 'tvm::ffi::ArrayObj'),
        72: ('ffi.Map', 'tvm::ffi::MapObj'),
        75: ('ffi.List', 'tvm::ffi::ListObj'),
        76: ('ffi.Dict', 'tvm::ffi::DictObj'),
    }

    def describe(self, ptr):
        ptr = ptr.cast(gdb.lookup_type('tvm::ffi::Object').pointer())
        header = ptr['header_']
        index = int(header['type_index'])
        address = int(header['deleter'])
        cache_key = (gdb.current_progspace(), index, address)
        if cache_key not in self.types:
            name, cpp = self.builtins.get(index, (f'ffi.Object(type={index})', None))
            if cpp is None:
                symbol = gdb.execute(f'info symbol {address:#x}', to_string=True)
                match = re.search(r'::Handler<(.+)>::Deleter_', symbol)
                if match:
                    cpp = match[1]
                    name = cpp.rsplit('::', 1)[-1].removesuffix('Node')
            try:
                typ = gdb.lookup_type(cpp) if cpp else None
            except gdb.error:
                typ = None
            self.types[cache_key] = name, typ
        name, typ = self.types[cache_key]
        return name, ptr.cast(typ.pointer()).dereference() if typ else None


_tvm_variable_resolver = TVMVariableResolver()


class TVMMapPrinter:
    """Iterate FFI maps in insertion order for both storage representations."""

    def __init__(self, node, name):
        self.node = node
        self.name = name

    def to_string(self):
        unit = 'buffers' if self.name == 'LayoutMap' else 'entries'
        return f'{self.name} ({int(self.node["size_"])} {unit})'

    def pairs(self):
        # map_base.h stores pairs of adjacent Any cells. Small maps are compact.
        cell = gdb.lookup_type('TVMFFIAny')
        data = self.node['data_']
        slots = int(self.node['slots_'])
        if slots & (1 << 63):
            items = data.cast(cell.pointer())
            for i in range(int(self.node['size_'])):
                yield items[2 * i], items[2 * i + 1]
            return

        # Dense map items also contain iteration links. Follow their insertion
        # order, using the block and item strides from the debug symbols.
        dense = gdb.lookup_type('tvm::ffi::DenseMapBaseObj')
        block_type = gdb.lookup_type('tvm::ffi::DenseMapBaseObj::Block')
        item_type = gdb.lookup_type('tvm::ffi::DenseMapBaseObj::ItemType')
        blocks = data.cast(block_type.pointer())
        index = int(self.node.address.cast(dense.pointer())['iter_list_head_'])
        for _ in range(int(self.node['size_'])):
            if not 0 <= index < slots:
                return
            block = blocks[index // 16]['bytes']
            items = block[16].address.cast(item_type.pointer())
            item = items[index % 16]
            cells = item['data'].address.cast(cell.pointer())
            yield cells[0], cells[1]
            index = int(item['next'])

    def children(self):
        for key, value in self.pairs():
            key_value = unpack_any(key)
            yield brief_value(key_value), unpack_any(value)


def unpack_any(cell):
    kind = int(cell['type_index'])
    if kind >= 64:
        _, node = _tvm_variable_resolver.describe(cell['v_obj'])
        return node if node is not None else cell['v_obj']
    if kind in (11, 12):
        return cell['v_bytes'].address.cast(gdb.lookup_type('char').pointer()).string(
            length=int(cell['small_str_len']), errors='replace')
    if kind == 0:
        return 'None'
    if kind == 2:
        return cell['v_int64'].cast(gdb.lookup_type('bool'))
    field = {1: 'v_int64', 3: 'v_float64', 5: 'v_dtype', 6: 'v_device', 8: 'v_c_str'}
    return cell[field.get(kind, 'v_ptr')]


def brief_value(value):
    if isinstance(value, str):
        return value
    printer = gdb.default_visualizer(value)
    if isinstance(printer, TVMVariablePrinter) and printer.key in ('Buffer', 'Var', 'SizeVar'):
        return _tvm_variable_resolver.summary(printer.key, printer.node)
    return str(printer.to_string()) if printer else str(value)


def data_fields(node):
    """Expose inherited IR operands as well as the fields of the concrete node."""
    for field in node.type.strip_typedefs().fields():
        if field.is_base_class:
            if str(field.type) != 'tvm::ffi::Object':
                yield from data_fields(node.cast(field.type))
        elif field.name and not field.artificial and hasattr(field, 'bitpos'):
            yield field.name, node[field]


BINARY = {
    'Add': '+', 'Sub': '-', 'Mul': '*', 'Div': '/', 'Mod': 'truncmod',
    'FloorDiv': '//', 'FloorMod': '%', 'LT': '<', 'LE': '<=', 'GT': '>',
    'GE': '>=', 'EQ': '==', 'NE': '!=', 'And': 'and', 'Or': 'or',
    'Min': 'min', 'Max': 'max',
}


PRECEDENCE = {
    'Or': 1, 'And': 2, 'EQ': 3, 'NE': 3, 'LT': 3, 'LE': 3, 'GT': 3, 'GE': 3,
    'Add': 4, 'Sub': 4, 'Mul': 5, 'Div': 5, 'FloorDiv': 5, 'FloorMod': 5,
}


def ir_text(name, node, depth=0, parent_precedence=0):
    # Each child remains expandable even when its parent preview is abbreviated.
    if depth >= 10 or node is None:
        return name
    resolver = _tvm_variable_resolver

    def operand(field, precedence=0):
        ptr = resolver.pointer(node[field])
        return ir_text(*resolver.describe(ptr), depth + 1, precedence) if int(ptr) else 'None'

    if name in BINARY:
        op = BINARY[name]
        if name not in PRECEDENCE:
            return f"{op}({operand('a')}, {operand('b')})"
        level = PRECEDENCE[name]
        # Group the right operand on ties to preserve the actual IR tree.
        a = operand('a', level + (level == 3))
        b = operand('b', level + 1)
        text = f'{a} {op} {b}'
        if level < parent_precedence:
            text = '(' + text + ')'
        return text if len(text) <= 400 else text[:397] + '...'
    if name in ('IntImm', 'FloatImm'):
        return str(node['value'])
    if name in ('Var', 'SizeVar', 'Buffer', 'Op'):
        return resolver.summary(name, node)
    if name in ('Copy', 'ReduceOp'):
        return f"{name}({operand('src')} -> {operand('dst')})"
    if name == 'Gemm':
        return f"Gemm({operand('a_')}, {operand('b_')} -> {operand('c_')})"
    if name == 'Fill':
        return f"Fill({operand('dst')}, {operand('value')})"
    if name == 'ParallelOp':
        return f"ParallelOp({operand('root_')})"
    if name == 'Target':
        return f"Target({operand('kind')})"
    if name == 'TargetKind':
        return resolver.text(node['name'])
    if name == 'Select':
        return f"select({operand('condition')}, {operand('true_value')}, {operand('false_value')})"
    if name == 'Range':
        return f"Range(min={operand('min')}, extent={operand('extent')})"
    if name == 'IterVar':
        return f"IterVar({operand('var')}, {operand('dom')})"
    if name == 'Cast':
        return f"{brief_value(node['dtype'])}({operand('value')})"
    if name == 'Not':
        return f"not {operand('a')}"
    if name in ('String', 'Bytes'):
        return node['data'].string(length=int(node['size']), errors='replace')
    detail = resolver.summary(name, node)
    return f'{name} {detail}' if detail else name


class TVMVariablePrinter:
    def __init__(self, key, node):
        self.key, self.node = key, node

    def is_tile_layout(self):
        return (self.key in ('Layout', 'Fragment', 'PartialFragment')
                and str(self.node.type.unqualified()).startswith('tvm::tl::'))

    def to_string(self):
        name = self.key.rsplit('.', 1)[-1]
        if self.key in ('ffi.Array', 'ffi.List'):
            size = int(self.node['size'])
            items = self.node['data'].cast(gdb.lookup_type('TVMFFIAny').pointer())
            parts = []
            for i in range(min(4, size)):
                kind = int(items[i]['type_index'])
                if kind in (71, 72, 75, 76):
                    parts.append(_tvm_variable_resolver.builtins[kind][0])
                else:
                    parts.append(brief_value(unpack_any(items[i]))[:400])
            if size > 4:
                parts.append('...')
            return f'{self.key[4:]} ({size}) [{", ".join(parts)}]'
        if self.is_tile_layout():
            resolver = _tvm_variable_resolver
            _, shape = resolver.describe(resolver.pointer(self.node['input_size_']))
            items = shape['data'].cast(gdb.lookup_type('TVMFFIAny').pointer())
            dims = []
            for i in range(int(shape['size'])):
                kind, expr = resolver.describe(items[i]['v_obj'])
                dims.append(str(expr['value']) if kind == 'IntImm' else kind)
            return f'{name} shape=[{", ".join(dims)}]'
        return ir_text(name, self.node)

    def children(self):
        if self.key in ('ffi.Array', 'ffi.List'):
            items = self.node['data'].cast(gdb.lookup_type('TVMFFIAny').pointer())
            for i in range(int(self.node['size'])):
                yield f'[{i}]', unpack_any(items[i])
            return
        if self.is_tile_layout():
            fields = ['input_size_', 'forward_index_']
            if self.key in ('Fragment', 'PartialFragment'):
                fields.extend(['forward_thread_', 'replicate_size_', 'thread_range_'])
            if self.key == 'PartialFragment':
                fields.append('combine_size_')
            for field in fields:
                yield field.rstrip('_'), self.node[field]
            return
        yield from data_fields(self.node)


class Summary:
    def __init__(self, text):
        self.text = text

    def to_string(self):
        return self.text


class StructPrinter(Summary):
    def __init__(self, node):
        super().__init__(str(node.type.strip_typedefs()).removeprefix('tvm::'))
        self.node = node

    def children(self):
        yield from data_fields(self.node)


class TVMStringPrinter:
    def __init__(self, value):
        self.value = value

    def to_string(self):
        return _tvm_variable_resolver.text(self.value)

    def display_hint(self):
        return 'string'


class TVMVariableLookup:
    name = 'tilelang-ir-tree'
    enabled = True

    def __call__(self, value):
        try:
            if value.is_optimized_out:
                return None
            typ = value.type.strip_typedefs()
            if typ.code in (gdb.TYPE_CODE_REF, gdb.TYPE_CODE_RVALUE_REF):
                value = value.referenced_value()
                typ = value.type.strip_typedefs()
            typename = str(typ.unqualified())
            if typ.code == gdb.TYPE_CODE_ARRAY and str(typ.target().unqualified()) == 'char':
                # Keep binary char buffers expandable. Display terminated text inline.
                lo, hi = typ.range()
                if hi >= lo and hi - lo < 4096 and int(value[hi]) == 0:
                    raw = bytes(gdb.selected_inferior().read_memory(value.address, hi - lo + 1))
                    if b'\0' not in raw[:-1]:
                        return Summary(repr(raw[:-1].decode('utf-8')))
                return None
            if typename in ('tvm::runtime::DataType', 'DLDataType'):
                dtype = value if typename == 'DLDataType' else value['data_']
                code, bits, lanes = (int(dtype[f]) for f in ('code', 'bits', 'lanes'))
                base = {0: 'int', 1: 'uint', 2: 'float', 3: 'handle', 4: 'bfloat',
                        5: 'complex', 6: 'bool'}.get(code, f'dtype({code})')
                return Summary(f'{base}{bits}' + (f'x{lanes}' if lanes != 1 else ''))
            if (typ.code == gdb.TYPE_CODE_PTR and typ.target().strip_typedefs().unqualified().code
                    in (gdb.TYPE_CODE_INT, gdb.TYPE_CODE_BOOL, gdb.TYPE_CODE_ENUM)
                    and typ.target().strip_typedefs().unqualified().sizeof > 1 and int(value)):
                # Numeric pointers such as extent_ptr keep their address and current value.
                return Summary(f'{int(value):#x} -> {value.dereference()}')
            if typename.startswith('tvm::ffi::Map<') and typename.endswith('::iterator'):
                it = value['itr']
                index = int(it['index'])
                owner = it['self']
                at_end = (int(owner['size_']) if int(owner['slots_']) >> 63 else (1 << 64) - 1)
                view = StructPrinter(value)
                view.text = 'Map.end()' if index == at_end else f'Map iterator (slot {index})'
                return view
            if typename in ('TVMFFIAny', 'tvm::ffi::Any', 'tvm::ffi::AnyView'):
                cell = value.address.cast(gdb.lookup_type('TVMFFIAny').pointer()).dereference()
                unpacked = unpack_any(cell)
                if isinstance(unpacked, str):
                    return Summary(unpacked)
                return gdb.default_visualizer(unpacked) or Summary(str(unpacked))
            if not typename.startswith('tvm::'):
                return None
            if typename == 'tvm::ffi::String':
                return TVMStringPrinter(value)
            if typ.code == gdb.TYPE_CODE_PTR:
                if not int(value):
                    return None
                typ = typ.target().strip_typedefs().unqualified()
                value = value.dereference()
                typename = str(typ)
            if typ.code != gdb.TYPE_CODE_STRUCT:
                return None
            if typename.endswith(('Node', 'Obj')) or typename == 'tvm::ffi::Object':
                ptr = value.address
            else:
                try:
                    ptr = value['data_']['data_']
                except gdb.error:
                    return StructPrinter(value)
                if ptr.type.strip_typedefs().code != gdb.TYPE_CODE_PTR:
                    return StructPrinter(value)
            if not int(ptr):
                return Summary('None')
            if typename.startswith('tvm::ffi::Map<'):
                # At -O0 GDB can list local maps before their constructor has run.
                try:
                    if int(ptr['header_']['type_index']) != 72:
                        return Summary('<no valid Map at this point>')
                except gdb.MemoryError:
                    return Summary('<no valid Map at this point>')
            key, node = _tvm_variable_resolver.describe(ptr)
            if key in ('ffi.Map', 'ffi.Dict'):
                layout_map = typename.startswith('tvm::ffi::Map<tvm::tirx::Buffer, tvm::tl::Layout,')
                return TVMMapPrinter(node, 'LayoutMap' if layout_map else key[4:])
            if node is not None:
                return TVMVariablePrinter(key, node)
            return Summary(f'{key} @ {int(ptr):#x}')
        except (gdb.error, KeyError, TypeError, ValueError):
            pass
        return None


# Conda's libstdc++ may be loaded without its GDB auto-load file.
def load_stl_printers():
    if any(getattr(p, 'name', '') == 'libstdc++-v6' for p in gdb.pretty_printers):
        return
    program = gdb.current_progspace().filename
    # cppdbg can source this file before loading the executable's symbols.
    prefix = Path(program).resolve().parents[1] if program else Path.home() / 'miniconda3/envs/tilelang'
    paths = sorted(prefix.glob('share/gcc-*/python'))
    if paths and str(paths[-1]) not in sys.path:
        sys.path.insert(0, str(paths[-1]))
    try:
        from libstdcxx.v6.printers import register_libstdcxx_printers
        register_libstdcxx_printers(None)
    except ImportError as exc:
        gdb.write(f'[tvm_gdb] libstdc++ printers unavailable: {exc}\n')


load_stl_printers()
# cppdbg also requests fully formatted stack arguments. Cap that inline preview;
# MI variable objects still fetch children independently at each expansion.
gdb.execute('set print max-depth 1')
# Reloading the helper replaces the old printer, so the current session can use it.
PrintTVMCommand()
PrintTVMTreeCommand()
gdb.pretty_printers[:] = [p for p in gdb.pretty_printers
                         if getattr(p, 'name', '') != 'tilelang-ir-tree']
gdb.pretty_printers.insert(0, TVMVariableLookup())
gdb.write('[tvm_gdb] Loaded ptvm, ptree and IR pretty-printers for Variables and Watch.\n')
