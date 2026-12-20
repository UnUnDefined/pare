target triple = "x86_64-unknown-linux-gnu"
define private i64 @count(ptr %p, i64 %n, i8 %key) {
entry:
  %empty = icmp eq i64 %n, 0
  br i1 %empty, label %zero, label %pre
zero:
  ret i64 0
pre:
  br label %loop
loop:
  %i = phi i64 [ 0, %pre ], [ %next, %loop ]
  %acc = phi i64 [ 0, %pre ], [ %sum, %loop ]
  %addr = getelementptr i8, ptr %p, i64 %i
  %v = load i8, ptr %addr
  %hit = icmp eq i8 %v, %key
  %add = zext i1 %hit to i64
  %sum = add i64 %acc, %add
  %next = add i64 %i, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret i64 %sum
}
