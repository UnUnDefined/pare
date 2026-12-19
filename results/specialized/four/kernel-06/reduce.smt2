(set-logic QF_BV)
(declare-fun b () (_ BitVec 32))
(declare-fun a () (_ BitVec 32))
(declare-fun src () (_ BitVec 32))
(declare-fun dst () (_ BitVec 32))
(assert (let ((a!1 (bvlshr (ite (bvult src a) #x00000000 (bvsub src a)) #x00000003))
      (a!2 (bvlshr (ite (bvult src b) #x00000000 (bvsub src b)) #x00000003))
      (a!4 (ite (bvult src (ite (bvule a b) a b))
                #x00000000
                (bvsub src (ite (bvule a b) a b)))))
(let ((a!3 (ite (bvuge (ite (bvuge dst a!1) dst a!1) a!2)
                (ite (bvuge dst a!1) dst a!1)
                a!2)))
  (distinct a!3
            (ite (bvuge dst (bvlshr a!4 #x00000003))
                 dst
                 (bvlshr a!4 #x00000003))))))
(check-sat-using (then (using-params simplify :som true) qfbv))
