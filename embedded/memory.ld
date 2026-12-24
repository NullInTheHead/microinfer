ENTRY(reset)
MEMORY {
  FLASH (rx) : ORIGIN = 0, LENGTH = 256K
  RAM (rw) : ORIGIN = 0x20000000, LENGTH = 64K
}
SECTIONS {
  .text : {
    KEEP(*(.vectors))
    *(.text*) *(.rodata*)
  } > FLASH
  .ARM.exidx : { *(.ARM.exidx*) } > FLASH
  flash_end = .;
  .data : { *(.data*) } > RAM
  .bss (NOLOAD) : {
    bss_start = .;
    *(.bss*) *(COMMON)
    . = ALIGN(8);
    bss_end = .;
  } > RAM
  stack_top = ORIGIN(RAM) + LENGTH(RAM);
  stack_limit = stack_top - 4096;
  ASSERT(SIZEOF(.data) == 0, "startup does not copy initialized RAM")
  ASSERT(bss_end <= stack_limit, "less than 4 KiB left for the stack")
  /DISCARD/ : { *(.comment) *(.note*) }
}
