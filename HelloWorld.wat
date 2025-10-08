(module
  (import "console" "log" (func $log (param i32) (param i32)))
  (import "js" "mem" (memory 1))
  
  (data (i32.const 0) "Hello World") ;; 값 전역 메모리에 저장됨
  (func (export "helloWorld")
      i32.const 0
      i32.const 11
      call $log
  )
)