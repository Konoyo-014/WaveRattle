PROCESSOR = select({
    "//:is_wide": "x86-64-v4+vbmi2+vnni+vpopcntdq",
    "//conditions:default": "",
})
