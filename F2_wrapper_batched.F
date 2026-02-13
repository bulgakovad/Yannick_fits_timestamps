c----------------------------------------------------------
c Batch evaluator (N elements in batch):
      subroutine F2_eval_both_batch(N, Q2, W, ccs, ccsp, ncc, 
     +                              F2_out_1Pi, F2_out_2Pi)

      implicit none

      integer N, ncc, i
      real*8  Q2(N), W(N)
      real*8  ccs(ncc), ccsp(ncc) 
      real*8  F2_out_1Pi(N), F2_out_2Pi(N)

Cf2py intent(in) :: N, Q2, W, ccs, ccsp, ncc
Cf2py depend(N) :: Q2, W, F2_out_1Pi, F2_out_2Pi
Cf2py depend(ncc) :: ccs, ccsp
Cf2py intent(out) :: F2_out_1Pi, F2_out_2Pi      
   
      do i = 1, N
         call F2_eval_both_point(Q2(i), W(i), ccs, ccsp, ncc, 
     +                           F2_out_1Pi(i), F2_out_2Pi(i))
      end do

      return
      end

c----------------------------------------------------------
c Batch evaluator for constrained model (N elements in batch):
      subroutine F2_constr_eval_both_batch(N, Q2, W, ccs, ccsp, ncc, 
     +                                     F2_out_1Pi, F2_out_2Pi)

      implicit none

      integer N, ncc, i
      real*8  Q2(N), W(N)
      real*8  ccs(ncc), ccsp(ncc) 
      real*8  F2_out_1Pi(N), F2_out_2Pi(N)

Cf2py intent(in) :: N, Q2, W, ccs, ccsp, ncc
Cf2py depend(N) :: Q2, W, F2_out_1Pi, F2_out_2Pi
Cf2py depend(ncc) :: ccs, ccsp
Cf2py intent(out) :: F2_out_1Pi, F2_out_2Pi      
   
      do i = 1, N
         call F2_constr_eval_both_point(Q2(i), W(i), ccs, ccsp, ncc, 
     +                                  F2_out_1Pi(i), F2_out_2Pi(i))
      end do

      return
      end

c----------------------------------------------------------
c Batch evaluator for lower-power model (N elements in batch):
      subroutine F2_lowpow_eval_both_batch(N, Q2, W, ccs, ccsp, ncc, 
     +                                     F2_out_1Pi, F2_out_2Pi)

      implicit none

      integer N, ncc, i
      real*8  Q2(N), W(N)
      real*8  ccs(ncc), ccsp(ncc) 
      real*8  F2_out_1Pi(N), F2_out_2Pi(N)

Cf2py intent(in) :: N, Q2, W, ccs, ccsp, ncc
Cf2py depend(N) :: Q2, W, F2_out_1Pi, F2_out_2Pi
Cf2py depend(ncc) :: ccs, ccsp
Cf2py intent(out) :: F2_out_1Pi, F2_out_2Pi      
   
      do i = 1, N
         call F2_lowpow_eval_both_point(Q2(i), W(i), ccs, ccsp, ncc, 
     +                                  F2_out_1Pi(i), F2_out_2Pi(i))
      end do

      return
      end     

c----------------------------------------------------------
c Batch evaluator for higher-power model [(...)^6 term] (N elements in batch):
      subroutine F2_highpow_eval_both_batch(N, Q2, W, ccs, ccsp, ncc, 
     +                                      F2_out_1Pi, F2_out_2Pi)

      implicit none

      integer N, ncc, i
      real*8  Q2(N), W(N)
      real*8  ccs(ncc), ccsp(ncc) 
      real*8  F2_out_1Pi(N), F2_out_2Pi(N)

Cf2py intent(in) :: N, Q2, W, ccs, ccsp, ncc
Cf2py depend(N) :: Q2, W, F2_out_1Pi, F2_out_2Pi
Cf2py depend(ncc) :: ccs, ccsp
Cf2py intent(out) :: F2_out_1Pi, F2_out_2Pi      
   
      do i = 1, N
         call F2_highpow_eval_both_point(Q2(i), W(i), ccs, ccsp, ncc, 
     +                                   F2_out_1Pi(i), F2_out_2Pi(i))
      end do

      return
      end   

c----------------------------------------------------------
c Batch evaluator for normalized model (N elements in batch):
      subroutine F2_norm_eval_both_batch(N, Q2, W, ccs, ccsp, ncc, 
     +                                   F2_out_1Pi, F2_out_2Pi)

      implicit none

      integer N, ncc, i
      real*8  Q2(N), W(N)
      real*8  ccs(ncc), ccsp(ncc) 
      real*8  F2_out_1Pi(N), F2_out_2Pi(N)

Cf2py intent(in) :: N, Q2, W, ccs, ccsp, ncc
Cf2py depend(N) :: Q2, W, F2_out_1Pi, F2_out_2Pi
Cf2py depend(ncc) :: ccs, ccsp
Cf2py intent(out) :: F2_out_1Pi, F2_out_2Pi      
   
      do i = 1, N
         call F2_norm_eval_both_point(Q2(i), W(i), ccs, ccsp, ncc, 
     +                                F2_out_1Pi(i), F2_out_2Pi(i))
      end do

      return
      end  


c----------------------------------------------------------
c Fast per-point evaluator:
      subroutine F2_eval_both_point(Q2i, Wi, ccs, ccsp, ncc,
     +                              F2_val_1Pi, F2_val_2Pi)

      implicit none

      integer ncc
      real*8  Q2i, Wi
      real*8  ccs(ncc), ccsp(ncc), F2_val_1Pi, F2_val_2Pi

c     ---- numeric constants (for stabilization of omegaPr-eval.) ----
      double precision   EPS, TINYQ2
      parameter         (EPS    = 2.2204460492503131D-16)
      parameter         (TINYQ2 = 1.0D-12)

Cf2py intent(in) :: Q2i, Wi, ccs, ccsp, ncc
Cf2py intent(out) :: F2_val_1Pi, F2_val_2Pi
Cf2py depend(ncc) :: ccs, ccsp

      real*8 t, x


      if (Q2i .le. TINYQ2) then
         x = 1.
      else
         t = (Wi*Wi)/Q2i
         if (t .gt. 1D0/EPS) then
           x = 1.
         else
           x = t/(1.+t)
         end if   
      end if   

      F2_val_1Pi =  ccs(1)*(x**3)+ccs(2)*(x**4)+ccs(3)*(x**5)

      F2_val_2Pi =  ccsp(1)*(x**3)+ccsp(2)*(x**4)+ccsp(3)*(x**5)

      return
      end

c----------------------------------------------------------
c Fast per-point evaluator:
      subroutine F2_constr_eval_both_point(Q2i, Wi, ccs, ccsp, ncc,
     +                                     F2_val_1Pi, F2_val_2Pi)

      implicit none

      integer ncc
      real*8  Q2i, Wi
      real*8  ccs(ncc), ccsp(ncc), F2_val_1Pi, F2_val_2Pi

c     ---- numeric constants (for stabilization of omegaPr-eval.) ----
      double precision   Q20, EPS, TINYQ2
      parameter         (Q20    = 2.774)
      parameter         (EPS    = 2.2204460492503131D-16)
      parameter         (TINYQ2 = 1.0D-12)

Cf2py intent(in) :: Q2i, Wi, ccs, ccsp, ncc
Cf2py intent(out) :: F2_val_1Pi, F2_val_2Pi
Cf2py depend(ncc) :: ccs, ccsp

      real*8 t, x, t0, x0


      if (Q2i .le. TINYQ2) then
         x = 1.
      else
         t = (Wi*Wi)/Q2i
         if (t .gt. 1D0/EPS) then
           x = 1.
         else
           x = t/(1.+t)
         end if   
      end if   

      t0 = (Wi*Wi)/Q20

      x0 = t0/(1.+t0)

      F2_val_1Pi =  ccs(1)*(x**3 - x0**3)+ccs(2)*(x**4 - x0**4)
     +             +ccs(3)*(x**5 - x0**5)

      F2_val_2Pi =  ccsp(1)*(x**3 - x0**3)+ccsp(2)*(x**4 - x0**4)
     +             +ccsp(3)*(x**5 - x0**5)

      return
      end

c----------------------------------------------------------
c Fast per-point evaluator for low-power model:
      subroutine F2_lowpow_eval_both_point(Q2i, Wi, ccs, ccsp, ncc,
     +                                     F2_val_1Pi, F2_val_2Pi)

      implicit none

      integer ncc
      real*8  Q2i, Wi
      real*8  ccs(ncc), ccsp(ncc), F2_val_1Pi, F2_val_2Pi

c     ---- numeric constants (for stabilization of omegaPr-eval.) ----
      double precision   EPS, TINYQ2
      parameter         (EPS    = 2.2204460492503131D-16)
      parameter         (TINYQ2 = 1.0D-12)

Cf2py intent(in) :: Q2i, Wi, ccs, ccsp, ncc
Cf2py intent(out) :: F2_val_1Pi, F2_val_2Pi
Cf2py depend(ncc) :: ccs, ccsp

      real*8 t, x


      if (Q2i .le. TINYQ2) then
         x = 1.
      else
         t = (Wi*Wi)/Q2i
         if (t .gt. 1D0/EPS) then
           x = 1.
         else
           x = t/(1.+t)
         end if   
      end if   

      F2_val_1Pi =  ccs(1)*(x)+ccs(2)*(x**2)+ccs(3)*(x**3)

      F2_val_2Pi =  ccsp(1)*(x)+ccsp(2)*(x**2)+ccsp(3)*(x**3)

      return
      end


c----------------------------------------------------------
c Fast per-point evaluator for higher-power model:
      subroutine F2_highpow_eval_both_point(Q2i, Wi, ccs, ccsp, ncc,
     +                                      F2_val_1Pi, F2_val_2Pi)

      implicit none

      integer ncc
      real*8  Q2i, Wi
      real*8  ccs(ncc), ccsp(ncc), F2_val_1Pi, F2_val_2Pi

c     ---- numeric constants (for stabilization of omegaPr-eval.) ----
      double precision   EPS, TINYQ2
      parameter         (EPS    = 2.2204460492503131D-16)
      parameter         (TINYQ2 = 1.0D-12)

Cf2py intent(in) :: Q2i, Wi, ccs, ccsp, ncc
Cf2py intent(out) :: F2_val_1Pi, F2_val_2Pi
Cf2py depend(ncc) :: ccs, ccsp

      real*8 t, x


      if (Q2i .le. TINYQ2) then
         x = 1.
      else
         t = (Wi*Wi)/Q2i
         if (t .gt. 1D0/EPS) then
           x = 1.
         else
           x = t/(1.+t)
         end if   
      end if   

      F2_val_1Pi =  ccs(1)*(x**3)+ccs(2)*(x**4)+ccs(3)*(x**5)
     +             +ccs(4)*(x**6) 

      F2_val_2Pi =  ccsp(1)*(x**3)+ccsp(2)*(x**4)+ccsp(3)*(x**5)
     +             +ccsp(4)*(x**6)

      return
      end


c----------------------------------------------------------
c Fast per-point evaluator for normalized model:
      subroutine F2_norm_eval_both_point(Q2i, Wi, ccs, ccsp, ncc,
     +                                   F2_val_1Pi, F2_val_2Pi)

      implicit none

      integer ncc
      real*8  Q2i, Wi
      real*8  ccs(ncc), ccsp(ncc), F2_val_1Pi, F2_val_2Pi

c     ---- numeric constants (for stabilization of omegaPr-eval.) ----
      double precision   EPS, TINYQ2
      parameter         (EPS    = 2.2204460492503131D-16)
      parameter         (TINYQ2 = 1.0D-12)

Cf2py intent(in) :: Q2i, Wi, ccs, ccsp, ncc
Cf2py intent(out) :: F2_val_1Pi, F2_val_2Pi
Cf2py depend(ncc) :: ccs, ccsp

      real*8 t, x


      if (Q2i .le. TINYQ2) then
         x = 1.
      else
         t = (Wi*Wi)/Q2i
         if (t .gt. 1D0/EPS) then
           x = 1.
         else
           x = t/(1.+t)
         end if   
      end if   

      F2_val_1Pi =  (x**3)+ccs(1)*(x**4)+ccs(2)*(x**5) 

      F2_val_2Pi =  (x**3)+ccsp(1)*(x**4)+ccsp(2)*(x**5)

      return
      end
