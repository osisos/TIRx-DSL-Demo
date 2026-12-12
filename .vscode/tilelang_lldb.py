"""Read TileLang layouts from DWARF and TVM-FFI storage without running target code."""

import re

import lldb


def field(value, name):
    return value.GetNonSyntheticValue().GetChildMemberWithName(name)


def ref_address(value):
    return field(field(value, "data_"), "data_").GetValueAsUnsigned()


def base_offset(typ):
    if typ.GetName() == "tvm::ffi::Object":
        return 0
    for i in range(typ.GetNumberOfDirectBaseClasses()):
        base = typ.GetDirectBaseClassAtIndex(i)
        offset = base_offset(base.GetType())
        if offset is not None:
            return base.GetOffsetInBytes() + offset
    return None


class Reader:
    def __init__(self, value):
        self.target = value.GetTarget()
        self.process = value.GetProcess()

    def at(self, address, typename):
        typ = self.target.FindFirstType(typename)
        return self.target.CreateValueFromAddress("node", lldb.SBAddress(address, self.target), typ)

    def text(self, string):
        cell = field(field(string, "data_"), "data_")
        if field(cell, "type_index").GetValueAsUnsigned() == 11:
            address = field(cell, "v_bytes").GetLoadAddress()
            length = field(cell, "small_str_len").GetValueAsUnsigned()
        else:
            obj = field(cell, "v_obj").GetValueAsUnsigned()
            header_size = self.target.FindFirstType("TVMFFIObject").GetByteSize()
            cell = self.at(obj + header_size, "TVMFFIByteArray")
            address = field(cell, "data").GetValueAsUnsigned()
            length = field(cell, "size").GetValueAsUnsigned()
        error = lldb.SBError()
        raw = self.process.ReadMemory(address, min(length, 128), error)
        return raw.decode(errors="replace") if error.Success() else "?"

    def render(self, address, depth=0):
        if not address or depth > 14:
            return "?"
        header = self.at(address, "TVMFFIObject")
        deleter = field(header, "deleter").GetValueAsUnsigned()
        symbol = self.target.ResolveLoadAddress(deleter).GetSymbol().GetName() or ""
        match = re.search(r'(?:Array)?Handler<(tvm::[\w:]+)', symbol)
        if not match:
            return "?"
        typename = match[1]
        typ = self.target.FindFirstType(typename)
        offset = base_offset(typ)
        if offset is None:
            return typename.split("::")[-1]
        node = self.at(address - offset, typename)
        kind = typename.split("::")[-1]

        def child(name):
            return self.render(ref_address(field(node, name)), depth + 1)

        def item(start, index):
            size = self.target.FindFirstType("TVMFFIAny").GetByteSize()
            cell = self.at(start + index * size, "TVMFFIAny")
            return self.render(field(cell, "v_obj").GetValueAsUnsigned(), depth + 1)

        if kind == "ArrayObj":
            header_size = self.target.FindFirstType("TVMFFIObject").GetByteSize()
            cell = self.at(address + header_size, "TVMFFISeqCell")
            start = field(cell, "data").GetValueAsUnsigned()
            n = field(cell, "size").GetValueAsUnsigned()
            entries = [item(start, i) for i in range(min(8, n))]
            return "[" + ", ".join(entries + (["…"] if n > 8 else [])) + "]"
        if kind in ("SmallMapBaseObj", "DenseMapBaseObj"):
            node = self.at(address, "tvm::ffi::MapBaseObj")
            n = field(node, "size_").GetValueAsUnsigned()
            start = field(node, "data_").GetValueAsUnsigned()
            if field(node, "slots_").GetValueAsUnsigned() >> 63 and n <= 4:
                pairs = [item(start, 2*i) + ": " + item(start, 2*i+1) for i in range(n)]
                return "{" + ", ".join(pairs) + "}"
            return f"Map({n} entries)"
        if kind == "FragmentNode":
            return f"shape={child('input_size_')}  index={child('forward_index_')}  thread={child('forward_thread_')}  replicate={child('replicate_size_')}"
        if kind == "BufferNode":
            return self.text(field(node, "name")) + child("shape")
        if kind in ("VarNode", "SizeVarNode"):
            return self.text(field(node, "name_hint"))
        if kind == "IntImmNode":
            return str(field(node, "value").GetValueAsSigned())
        operators = {"AddNode": "+", "SubNode": "-", "MulNode": "*",
                     "FloorDivNode": "//", "FloorModNode": "%"}
        if kind in operators:
            return f"({child('a')} {operators[kind]} {child('b')})"
        if kind == "RangeNode":
            return f"min={child('min')} extent={child('extent')}"
        return kind


def summary(value, _):
    return Reader(value).render(ref_address(value))


class FragmentChildren:
    fields = (("shape", "input_size_"), ("forward_index", "forward_index_"),
              ("forward_thread", "forward_thread_"), ("replicate", "replicate_size_"))

    def __init__(self, value, _):
        self.value = value
        self.update()

    def update(self):
        self.children = []
        reader = Reader(self.value)
        address = ref_address(self.value)
        typ = reader.target.FindFirstType("tvm::tl::FragmentNode")
        offset = base_offset(typ)
        if address and offset is not None:
            node = reader.at(address - offset, typ.GetName())
            for label, member in self.fields:
                child = field(node, member)
                if child.IsValid():
                    self.children.append(child.Clone(label))
        return False

    def num_children(self):
        return len(self.children)

    def get_child_index(self, name):
        return next((i for i, child in enumerate(self.children)
                     if child.GetName() == name), -1)

    def get_child_at_index(self, index):
        return self.children[index] if 0 <= index < len(self.children) else None


def __lldb_init_module(debugger, _):
    pattern = r"^(tvm::tl::(Layout|Fragment)|tvm::tirx::(Buffer|Var)|tvm::(PrimExpr|Range)|tvm::ffi::(Map|Array)<.+>)$"
    debugger.HandleCommand(f"type summary add -w tilelang -x '{pattern}' -F {__name__}.summary")
    debugger.HandleCommand(f"type synthetic add -w tilelang tvm::tl::Fragment -l {__name__}.FragmentChildren")
    debugger.HandleCommand("type category enable tilelang")
