(module
  (memory (export "memory") 1)

  ;; How many steps all points of a picture of w x h take before they leave the circle, at most `most` each
  (func (export "mandelbrot") (param $w i32) (param $h i32) (param $most i32) (result i32)
    (local $x i32) (local $y i32) (local $n i32) (local $sum i32)
    (local $cr f64) (local $ci f64) (local $zr f64) (local $zi f64) (local $t f64)
    (loop $rows
      (local.set $x (i32.const 0))
      (local.set $ci (f64.sub (f64.div (f64.mul (f64.convert_i32_s (local.get $y)) (f64.const 2.4)) (f64.convert_i32_s (local.get $h))) (f64.const 1.2)))
      (loop $columns
        (local.set $cr (f64.sub (f64.div (f64.mul (f64.convert_i32_s (local.get $x)) (f64.const 3.2)) (f64.convert_i32_s (local.get $w))) (f64.const 2.2)))
        (local.set $zr (f64.const 0)) (local.set $zi (f64.const 0)) (local.set $n (i32.const 0))
        (block $out
          (loop $steps
            (br_if $out (i32.ge_s (local.get $n) (local.get $most)))
            (br_if $out (f64.gt (f64.add (f64.mul (local.get $zr) (local.get $zr)) (f64.mul (local.get $zi) (local.get $zi))) (f64.const 4)))
            (local.set $t (f64.add (f64.sub (f64.mul (local.get $zr) (local.get $zr)) (f64.mul (local.get $zi) (local.get $zi))) (local.get $cr)))
            (local.set $zi (f64.add (f64.mul (f64.mul (f64.const 2) (local.get $zr)) (local.get $zi)) (local.get $ci)))
            (local.set $zr (local.get $t))
            (local.set $n (i32.add (local.get $n) (i32.const 1)))
            (br $steps)))
        (local.set $sum (i32.add (local.get $sum) (local.get $n)))
        (br_if $columns (i32.lt_s (local.tee $x (i32.add (local.get $x) (i32.const 1))) (local.get $w))))
      (br_if $rows (i32.lt_s (local.tee $y (i32.add (local.get $y) (i32.const 1))) (local.get $h))))
    (local.get $sum))

  ;; Quicksort of the i32 from `lo` to `hi`, both are addresses
  (func $quick (param $lo i32) (param $hi i32)
    (local $i i32) (local $j i32) (local $p i32) (local $a i32) (local $b i32)
    (if (i32.ge_s (local.get $lo) (local.get $hi)) (then (return)))
    (local.set $p (i32.load (i32.and (i32.shr_u (i32.add (local.get $lo) (local.get $hi)) (i32.const 1)) (i32.const -4))))
    (local.set $i (local.get $lo)) (local.set $j (local.get $hi))
    (block $done
      (loop $swap
        (loop $up
          (local.set $a (i32.load (local.get $i)))
          (if (i32.lt_s (local.get $a) (local.get $p)) (then (local.set $i (i32.add (local.get $i) (i32.const 4))) (br $up))))
        (loop $down
          (local.set $b (i32.load (local.get $j)))
          (if (i32.gt_s (local.get $b) (local.get $p)) (then (local.set $j (i32.sub (local.get $j) (i32.const 4))) (br $down))))
        (br_if $done (i32.gt_s (local.get $i) (local.get $j)))
        (i32.store (local.get $i) (local.get $b))
        (i32.store (local.get $j) (local.get $a))
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (local.set $j (i32.sub (local.get $j) (i32.const 4)))
        (br_if $swap (i32.le_s (local.get $i) (local.get $j)))))
    (call $quick (local.get $lo) (local.get $j))
    (call $quick (local.get $i) (local.get $hi)))

  ;; Fills n numbers from a generator, sorts them and says how many places are in order
  (func (export "sort") (param $n i32) (param $seed i32) (result i32)
    (local $i i32) (local $ok i32)
    (loop $fill
      (local.set $seed (i32.add (i32.mul (local.get $seed) (i32.const 1103515245)) (i32.const 12345)))
      (i32.store (i32.shl (local.get $i) (i32.const 2)) (i32.shr_s (local.get $seed) (i32.const 8)))
      (br_if $fill (i32.lt_s (local.tee $i (i32.add (local.get $i) (i32.const 1))) (local.get $n))))
    (call $quick (i32.const 0) (i32.shl (i32.sub (local.get $n) (i32.const 1)) (i32.const 2)))
    (local.set $i (i32.const 1))
    (loop $check
      (local.set $ok (i32.add (local.get $ok)
        (i32.le_s (i32.load (i32.shl (i32.sub (local.get $i) (i32.const 1)) (i32.const 2))) (i32.load (i32.shl (local.get $i) (i32.const 2))))))
      (br_if $check (i32.lt_s (local.tee $i (i32.add (local.get $i) (i32.const 1))) (local.get $n))))
    (local.get $ok))

  ;; CRC-32 of the first n bytes, with a table of 16 entries above them
  (func (export "crc") (param $n i32) (result i32)
    (local $i i32) (local $k i32) (local $c i32)
    (loop $entries
      (local.set $c (local.get $i)) (local.set $k (i32.const 0))
      (loop $bits
        (local.set $c (i32.xor (i32.shr_u (local.get $c) (i32.const 1)) (i32.and (i32.const 0xedb88320) (i32.sub (i32.const 0) (i32.and (local.get $c) (i32.const 1))))))
        (br_if $bits (i32.lt_s (local.tee $k (i32.add (local.get $k) (i32.const 1))) (i32.const 4))))
      (i32.store (i32.add (i32.const 60000) (i32.shl (local.get $i) (i32.const 2))) (local.get $c))
      (br_if $entries (i32.lt_s (local.tee $i (i32.add (local.get $i) (i32.const 1))) (i32.const 16))))
    (local.set $c (i32.const -1)) (local.set $i (i32.const 0))
    (loop $bytes
      (local.set $c (i32.xor (local.get $c) (i32.load8_u (local.get $i))))
      (local.set $c (i32.xor (i32.shr_u (local.get $c) (i32.const 4)) (i32.load (i32.add (i32.const 60000) (i32.shl (i32.and (local.get $c) (i32.const 15)) (i32.const 2))))))
      (local.set $c (i32.xor (i32.shr_u (local.get $c) (i32.const 4)) (i32.load (i32.add (i32.const 60000) (i32.shl (i32.and (local.get $c) (i32.const 15)) (i32.const 2))))))
      (br_if $bytes (i32.lt_s (local.tee $i (i32.add (local.get $i) (i32.const 1))) (local.get $n))))
    (i32.xor (local.get $c) (i32.const -1))))
