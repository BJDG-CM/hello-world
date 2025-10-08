SECTION .data
Msg: db "Hello world!", 10
Len: equ $-Msg

global _start
_start:
    mov eax,4
    mov ebx,1
    mov ecx,Msg
    mov edx,Len
    int 80H

    mov eax,1
    mov ebx,0
    int 80H