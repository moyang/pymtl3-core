"""
==========================================================================
HpRenameTable.py
==========================================================================
Speculative Integer (RAT) and Floating-Point (FRAT) Register Alias Table
with a **16-Slot Hardware Branch Checkpoint Table** for `HpOooProc`
(`width=10`, `rob_size=512`, `RobTagT=Bits9`).

Why Hardware Branch Checkpointing?
  On a 512-entry ROB, replaying surviving ROB entries linearly on branch
  misprediction would require scanning up to 512 slots. Instead, like
  Apple M-series and ARM Neoverse V-series supercores, `HpRenameTable`
  snapshots the speculative Int/FP RAT into one of 16 checkpoint slots
  whenever a control-flow instruction (`is_ctrl`) dispatches.

Exact O(32) 1-Cycle Recovery Invariant:
  When branch `B` (tag `T_B`, checkpoint `cid`) mispredicts while the
  post-commit ROB head is `recover_head` and surviving count is
  `recover_cnt = (T_B - recover_head) + 1`:
    For each architectural register `r in 0..31`:
      `live(r) = chk_v[cid][r] & (zext(chk_tag[cid][r] - recover_head, 10) < recover_cnt)`
  Because `B` has not committed, the circular interval
  `[recover_head, T_B]` contains *precisely* the uncommitted instructions
  older than or equal to `B`, with zero wrap-around tag aliasing. Any
  older mapping that already retired falls outside `[recover_head, T_B]`
  and is cleared automatically, while `B`'s own link register (`JAL`/`JALR`)
  remains live!

Every loop in this module has at most 32 iterations -> zero Python
fallback blocks under C++17 & Rust JIT and clean Verilator translation.

Author : Moyang Wang (moyangwang@gmail.com)
  Date : Dec 20, 2026
"""

from pymtl3 import *

#-------------------------------------------------------------------------
# HpRenameTable
#-------------------------------------------------------------------------

class HpRenameTable( Component ):

  def construct(
    s,
    width    : int = 10,
    rob_size : int = 512,
    nchk     : int = 16,
  ):
    assert 4 <= width <= 12
    assert rob_size in ( 256, 512 )
    assert nchk == 16

    tag_bits = rob_size.bit_length() - 1
    cnt_bits = rob_size.bit_length()
    RobTagT  = mk_bits( tag_bits )
    RobCntT  = mk_bits( cnt_bits )

    #---------------------------------------------------------------------
    # Interface
    #---------------------------------------------------------------------

    # Flush & O(32) 1-cycle checkpoint recovery
    s.flush         = InPort( Bits1   )
    s.recover_en    = InPort( Bits1   )
    s.recover_cid   = InPort( Bits4   )
    s.recover_rob   = InPort( RobTagT )
    s.recover_head  = InPort( RobTagT )
    s.recover_cnt   = InPort( RobCntT )
    s.rob_head      = InPort( RobTagT )

    # W-wide commit clear ports
    s.commit_cnt    = InPort( Bits4   )
    s.commit_en     = [ InPort( Bits1   ) for _ in range( width ) ]
    s.commit_we_x   = [ InPort( Bits1   ) for _ in range( width ) ]
    s.commit_we_f   = [ InPort( Bits1   ) for _ in range( width ) ]
    s.commit_rd     = [ InPort( Bits5   ) for _ in range( width ) ]
    s.commit_rob    = [ InPort( RobTagT ) for _ in range( width ) ]

    # W-wide in-order dispatch allocation ports (at most 1 checkpoint/cycle)
    s.disp_en       = [ InPort( Bits1   ) for _ in range( width ) ]
    s.disp_we_x     = [ InPort( Bits1   ) for _ in range( width ) ]
    s.disp_we_f     = [ InPort( Bits1   ) for _ in range( width ) ]
    s.disp_rd       = [ InPort( Bits5   ) for _ in range( width ) ]
    s.disp_rob      = [ InPort( RobTagT ) for _ in range( width ) ]

    s.chk_alloc_en   = InPort( Bits1   )
    s.chk_alloc_lane = InPort( Bits4   )
    s.chk_alloc_rob  = InPort( RobTagT )

    # Layer-0 registered outputs (zero combinational input dependencies)
    s.rat_valid     = [ OutPort( Bits1   ) for _ in range( 32 ) ]
    s.rat_tag       = [ OutPort( RobTagT ) for _ in range( 32 ) ]
    s.frat_valid    = [ OutPort( Bits1   ) for _ in range( 32 ) ]
    s.frat_tag      = [ OutPort( RobTagT ) for _ in range( 32 ) ]
    s.chk_avail     = OutPort( Bits1 )
    s.chk_free_id   = OutPort( Bits4 )

    #---------------------------------------------------------------------
    # Internal Storage
    #---------------------------------------------------------------------

    s.i_valid    = [ Wire( Bits1   ) for _ in range( 32 ) ]
    s.i_tag      = [ Wire( RobTagT ) for _ in range( 32 ) ]
    s.f_valid    = [ Wire( Bits1   ) for _ in range( 32 ) ]
    s.f_tag      = [ Wire( RobTagT ) for _ in range( 32 ) ]

    # 16-slot Branch Checkpoint Table (flat 16*32 = 512 tag entries, O(1) reset)
    s.chk_v_mask = Wire( Bits16 )
    s.chk_rob    = [ Wire( RobTagT ) for _ in range( 16 ) ]
    s.chk_iv     = [ Wire( Bits32  ) for _ in range( 16 ) ]
    s.chk_fv     = [ Wire( Bits32  ) for _ in range( 16 ) ]
    s.chk_it     = [ Wire( RobTagT ) for _ in range( 512 ) ]
    s.chk_ft     = [ Wire( RobTagT ) for _ in range( 512 ) ]

    # Combinational next-RAT & branch-checkpoint snapshot wires (keeps @update_ff loops tiny for Verilator 5.020)
    s.nxt_iv_w   = [ Wire( Bits1   ) for _ in range( 32 ) ]
    s.nxt_it_w   = [ Wire( RobTagT ) for _ in range( 32 ) ]
    s.nxt_fv_w   = [ Wire( Bits1   ) for _ in range( 32 ) ]
    s.nxt_ft_w   = [ Wire( RobTagT ) for _ in range( 32 ) ]
    s.snap_it_w  = [ Wire( RobTagT ) for _ in range( 32 ) ]
    s.snap_ft_w  = [ Wire( RobTagT ) for _ in range( 32 ) ]
    s.snap_iv_w  = Wire( Bits32 )
    s.snap_fv_w  = Wire( Bits32 )

    #---------------------------------------------------------------------
    # 0. Layer-0 Registered Table & Checkpoint-Availability Outputs
    #---------------------------------------------------------------------

    @update
    def up_out():
      for r in range( 32 ):
        s.rat_valid[ r ]  @= s.i_valid[ r ]
        s.rat_tag[ r ]    @= s.i_tag[ r ]
        s.frat_valid[ r ] @= s.f_valid[ r ]
        s.frat_tag[ r ]   @= s.f_tag[ r ]

      avail = b1( 0 )
      fid   = b4( 0 )
      for c in range( 16 ):
        bit_c = trunc( s.chk_v_mask >> zext( b4( c ), 16 ), 1 )
        if ( avail == b1( 0 ) ) & ( bit_c == b1( 0 ) ):
          avail = b1( 1 )
          fid   = b4( c )
      s.chk_avail   @= avail
      s.chk_free_id @= fid

    #---------------------------------------------------------------------
    # 1. Combinational Post-Commit / Post-Dispatch RAT & Checkpoint Snapshot
    #---------------------------------------------------------------------

    @update
    def up_rat_next():
      snap_iv = b32( 0 )
      snap_fv = b32( 0 )

      for r in range( 32 ):
        r5   = b5( r )
        iv_r = s.i_valid[ r ]
        it_r = s.i_tag[ r ]
        fv_r = s.f_valid[ r ]
        ft_r = s.f_tag[ r ]

        # Apply W-wide commit clears
        for c in range( width ):
          if s.commit_en[ c ] == b1( 1 ):
            if s.commit_we_x[ c ] & ( s.commit_rd[ c ] == r5 ) & ( r5 != b5( 0 ) ):
              if iv_r & ( it_r == s.commit_rob[ c ] ):
                iv_r = b1( 0 )
            if s.commit_we_f[ c ] & ( s.commit_rd[ c ] == r5 ):
              if fv_r & ( ft_r == s.commit_rob[ c ] ):
                fv_r = b1( 0 )

        # Apply W-wide dispatch updates (capture snapshot right after chk_alloc_lane!)
        s_iv_r = iv_r
        s_it_r = it_r
        s_fv_r = fv_r
        s_ft_r = ft_r

        for k in range( width ):
          if s.disp_en[ k ] == b1( 1 ):
            if s.disp_we_x[ k ] & ( s.disp_rd[ k ] == r5 ) & ( r5 != b5( 0 ) ):
              iv_r = b1( 1 )
              it_r = s.disp_rob[ k ]
            if s.disp_we_f[ k ] & ( s.disp_rd[ k ] == r5 ):
              fv_r = b1( 1 )
              ft_r = s.disp_rob[ k ]
          if b4( k ) == s.chk_alloc_lane:
            s_iv_r = iv_r
            s_it_r = it_r
            s_fv_r = fv_r
            s_ft_r = ft_r

        s.nxt_iv_w[ r ]  @= iv_r
        s.nxt_it_w[ r ]  @= it_r
        s.nxt_fv_w[ r ]  @= fv_r
        s.nxt_ft_w[ r ]  @= ft_r
        s.snap_it_w[ r ] @= s_it_r
        s.snap_ft_w[ r ] @= s_ft_r
        if s_iv_r == b1( 1 ):
          snap_iv = snap_iv | ( b32( 1 ) << zext( r5, 32 ) )
        if s_fv_r == b1( 1 ):
          snap_fv = snap_fv | ( b32( 1 ) << zext( r5, 32 ) )

      s.snap_iv_w @= snap_iv
      s.snap_fv_w @= snap_fv

    #---------------------------------------------------------------------
    # 2. Sequential Flush, O(32) Checkpoint Recovery, Commit & Dispatch
    #---------------------------------------------------------------------

    @update_ff
    def up_rat_ff():
      if s.reset | s.flush:
        s.chk_v_mask <<= b16( 0 )
        for r in range( 32 ):
          s.i_valid[ r ] <<= b1( 0 )
          s.f_valid[ r ] <<= b1( 0 )
          if s.reset:
            s.i_tag[ r ] <<= RobTagT( 0 )
            s.f_tag[ r ] <<= RobTagT( 0 )
      elif s.recover_en == b1( 1 ):
        # 1. O(32) 1-cycle restore from branch checkpoint `recover_cid`
        cid    = s.recover_cid
        iv_m   = s.chk_iv[ cid ]
        fv_m   = s.chk_fv[ cid ]
        for r in range( 32 ):
          slot = concat( cid, b5( r ) )
          it_r = s.chk_it[ slot ]
          ft_r = s.chk_ft[ slot ]
          iv_b = trunc( iv_m >> zext( b5( r ), 32 ), 1 )
          fv_b = trunc( fv_m >> zext( b5( r ), 32 ), 1 )
          li   = iv_b & ( zext( it_r - s.recover_head, cnt_bits ) < s.recover_cnt )
          lf   = fv_b & ( zext( ft_r - s.recover_head, cnt_bits ) < s.recover_cnt )
          s.i_valid[ r ] <<= li
          s.i_tag[ r ]   <<= it_r
          s.f_valid[ r ] <<= lf
          s.f_tag[ r ]   <<= ft_r

        # 2. Free checkpoints younger than or equal to mispredicted branch
        #    AND any older checkpoints that committed this cycle.
        br_age   = s.recover_rob - s.rob_head
        new_mask = s.chk_v_mask
        for c in range( 16 ):
          bit_c = trunc( s.chk_v_mask >> zext( b4( c ), 16 ), 1 )
          if bit_c == b1( 1 ):
            c_age = s.chk_rob[ c ] - s.rob_head
            if (
              ( c_age >= br_age ) |
              ( zext( c_age, cnt_bits ) < zext( s.commit_cnt, cnt_bits ) )
            ):
              new_mask = new_mask & ( ~( b16( 1 ) << zext( b4( c ), 16 ) ) )
        s.chk_v_mask <<= new_mask
      else:
        # 1. Compute post-commit-clear + post-dispatch RAT state per register
        #    so we can snapshot an exact post-branch-lane checkpoint AND
        #    commit the final post-bundle RAT in one O(32) loop!
        new_mask = s.chk_v_mask

        # Free any checkpoints belonging to committing instructions
        if s.commit_cnt != b4( 0 ):
          for c in range( 16 ):
            bit_c = trunc( s.chk_v_mask >> zext( b4( c ), 16 ), 1 )
            if bit_c == b1( 1 ):
              c_age = s.chk_rob[ c ] - s.rob_head
              if zext( c_age, cnt_bits ) < zext( s.commit_cnt, cnt_bits ):
                new_mask = new_mask & ( ~( b16( 1 ) << zext( b4( c ), 16 ) ) )

        aid = s.chk_free_id
        for r in range( 32 ):
          s.i_valid[ r ] <<= s.nxt_iv_w[ r ]
          s.i_tag[ r ]   <<= s.nxt_it_w[ r ]
          s.f_valid[ r ] <<= s.nxt_fv_w[ r ]
          s.f_tag[ r ]   <<= s.nxt_ft_w[ r ]

        if s.chk_alloc_en == b1( 1 ):
          for r in range( 32 ):
            s.chk_it[ concat( aid, b5( r ) ) ] <<= s.snap_it_w[ r ]
            s.chk_ft[ concat( aid, b5( r ) ) ] <<= s.snap_ft_w[ r ]
          s.chk_rob[ aid ] <<= s.chk_alloc_rob
          s.chk_iv[ aid ]  <<= s.snap_iv_w
          s.chk_fv[ aid ]  <<= s.snap_fv_w
          new_mask = new_mask | ( b16( 1 ) << zext( aid, 16 ) )

        s.chk_v_mask <<= new_mask

  #-----------------------------------------------------------------------
  # Line Trace
  #-----------------------------------------------------------------------

  def line_trace( s ):
    if int( s.flush ):
      return "~RAT"
    if int( s.recover_en ):
      return "RRAT"
    return f"CK{bin( int( s.chk_v_mask ) ).count( '1' ):02d}"
