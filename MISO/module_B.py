import os
import time
import argparse
import pickle
from contextlib import contextmanager
import pipeline as lpf
from src.direction_targets import (resolve_direction_targets, validate_directions,
                                   direction_angles, DIRECTION_FLAG_DEG)
from rdkit.Geometry import rdGeometry
import numpy as np


# ============================================================================
# TIMING UTILITY
# ============================================================================

class PipelineTimer:
    def __init__(self):
        self.records = []  # List of (label, elapsed, level)
        self._stack = []

    @contextmanager
    def section(self, label, level=0):
        start = time.perf_counter()
        self._stack.append(label)
        try:
            yield
        finally:
            elapsed = time.perf_counter() - start
            self.records.append((label, elapsed, level))
            self._stack.pop()

    def _fmt(self, seconds):
        if seconds >= 3600:
            return f"{seconds/3600:.2f} hr"
        elif seconds >= 60:
            return f"{seconds/60:.2f} min"
        else:
            return f"{seconds:.3f} s"

    def report(self):
        print("\n" + "="*70)
        print("TIMING REPORT")
        print("="*70)

        # Top-level total (level==0 entries)
        top_level = [(l, e) for l, e, lv in self.records if lv == 0]
        total = sum(e for _, e in top_level)

        for label, elapsed, level in self.records:
            indent = "  " * level
            time_str = self._fmt(elapsed)

            if level == 0:
                pct = (elapsed / total * 100) if total > 0 else 0
                print(f"  {indent}{label:<50} {time_str:>12}  ({pct:5.1f}%)")
            else:
                print(f"  {indent}{label:<50} {time_str:>12}")

        print("-"*70)
        print(f"  {'TOTAL':<50} {self._fmt(total):>12}")
        print("="*70)

    def polymer_summary(self, n_polymers):
        """Print per-polymer timing breakdown."""
        print("\n" + "="*70)
        print("PER-POLYMER TIMING BREAKDOWN")
        print("="*70)

        for p in range(1, n_polymers + 1):
            tag = f"P{p}"
            polymer_records = [(l, e, lv) for l, e, lv in self.records
                               if l.startswith(tag + " ")]
            if not polymer_records:
                continue

            polymer_total = next((e for l, e, lv in polymer_records
                                  if lv == 1 and "total" in l.lower()), None)

            print(f"\n  Polymer {p}:")
            for label, elapsed, level in polymer_records:
                indent = "  " * (level - 1)
                time_str = self._fmt(elapsed)
                if polymer_total and level > 1:
                    pct = (elapsed / polymer_total * 100)
                    print(f"    {indent}{label:<48} {time_str:>12}  ({pct:5.1f}%)")
                else:
                    print(f"    {indent}{label:<48} {time_str:>12}")

        print("="*70)


# ============================================================================
# ARGUMENT PARSING
# ============================================================================

def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Build and optimize LPS structures from YAML configuration"
    )
    parser.add_argument(
        "--input_file", "-i",
        type=str,
        required=True,
        help="Path to the YAML configuration file"
    )
    parser.add_argument(
        "--iterations", "-n",
        type=int,
        default=100,
        help="Number of iterations for molecule alignment (default: 10000)"
    )
    parser.add_argument(
        "--n_polymers", "-p",
        type=int,
        default=5,
        help="Number of independent polymers to generate (default: 5)"
    )
    parser.add_argument(
        "--phase1_kicks",
        action="store_true",
        default=False,
        help="Enable stochastic kicks during phase 1 minimization to escape torsional local minima"
    )
    parser.add_argument(
        "--debug_checkpoints",
        action="store_true",
        default=False,
        help="Save intermediate SDF structures (pre-opt, post-phase1, post-phase2 for atom "
             "runs; pre-refine for sugar only rigid runs) next to the final structure"
    )
    parser.add_argument(
        "--faces",
        choices=["enumerate", "legacy"],
        default="enumerate",
        help="enumerate: each polymer is built in a different face state "
             "(which face of every ring points up: 00, 01, 10, 11 for a dimer). "
             "legacy: previous behaviour, polymers differ only by random fallback sampling."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed for face state sampling and fallback rotations (default: 0)"
    )
    parser.add_argument(
        "--duplicate_rmsd",
        type=float,
        default=0.25,
        help="Assembled polymers closer than this RMSD (Angstrom) to an earlier "
             "polymer are reported as duplicates (default: 0.25)"
    )
    parser.add_argument(
        "--no_screen",
        action="store_true",
        help="Do not pre screen faces per sugar (try every face state)"
    )
    parser.add_argument(
        "--no_joint_rotation",
        action="store_true",
        help="Skip the joint rotation of all sugars about their fixed COMs after assembly"
    )
    parser.add_argument(
        "--max_gap",
        type=float,
        default=6.0,
        help="Reject a face state if any linkage C...C stays above this after the joint "
             "rotation (Angstrom, default: 6.0). A linkage the layout cannot close "
             "(2.86 A is the strict limit) is accepted below this, built with a long "
             "bond and reported as stretch; REFINE then shares the error between the "
             "bond and the xy positions (see --k_xy)."
    )
    parser.add_argument(
        "--pool_factor",
        type=int,
        default=4,
        help="Face states kept in reserve per requested polymer, to replace rejected "
             "states (default: 4)"
    )
    parser.add_argument(
        "--refine",
        choices=["rigid", "atom", "auto"],
        default="rigid",
        help="rigid (default): REFINE with rigid sugar beads (templates kept exactly, "
             "glycosidic O rigid in its donor, xy at the experimental position, z free; "
             "lipids, PEtN, phosphates and peptides free). atom: the previous atom level "
             "MMFF minimisation and Langevin MD. auto: rigid whenever there are sugars, "
             "atom when a peptide is present. A system without sugars has nothing to "
             "keep rigid and always uses atom."
    )
    parser.add_argument(
        "--r0_xy",
        type=float,
        default=0.5,
        help="Rigid REFINE: free radius (Angstrom) of each sugar COM around its "
             "experimental xy before the restraint acts (default: 0.5)"
    )
    parser.add_argument(
        "--k_xy",
        type=float,
        default=50.0,
        help="Rigid REFINE: stiffness (kcal/mol/A^2) of the xy restraint outside r0_xy "
             "(default: 50). Decides where a too long linkage puts its error: low values "
             "move the sugars off their circles and keep the bond short, high values keep "
             "the circles and stretch the bond."
    )
    parser.add_argument(
        "--gravity",
        type=float,
        default=None,
        help="Rigid REFINE: gravity towards the surface (default: DEFAULT_GRAVITY from "
             "src/constants.py, 2.0 unless the DEFAULT_GRAVITY environment variable is set)"
    )
    parser.add_argument(
        "--compression_steps",
        type=int,
        default=None,
        help="Rigid REFINE: number of press increments (default: DEFAULT_COMPRESSION_STEPS "
             "from src/constants.py, 100 unless the environment variable is set). More "
             "steps give a softer press."
    )
    parser.add_argument(
        "--ceiling_margin",
        type=float,
        default=1.0,
        help="Rigid REFINE: ceiling height above the thickest rigid sugar (Angstrom, default: 1.0)"
    )
    parser.add_argument(
        "--r0_ca",
        type=float,
        default=1.0,
        help="Rigid REFINE with a peptide: radius (Angstrom) around each Calpha circle "
             "inside which the Calpha moves freely in x and y (default: 1.0). The circles "
             "are centres of bright STM spots, not atom positions."
    )
    parser.add_argument(
        "--k_ca",
        type=float,
        default=50.0,
        help="Rigid REFINE with a peptide: stiffness (kcal/mol/A^2) of the Calpha restraint "
             "outside r0_ca (default: 50, as k_xy for sugars)"
    )
    parser.add_argument(
        "--r0_func",
        type=float,
        default=1.0,
        help="Rigid REFINE with a peptide: radius (Angstrom) around each functional circle "
             "inside which the residue's functional point moves freely in x and y (default: 1.0)"
    )
    parser.add_argument(
        "--k_func",
        type=float,
        default=50.0,
        help="Rigid REFINE with a peptide: stiffness (kcal/mol/A^2) of the functional point "
             "restraint outside r0_func (default: 50)"
    )
    args = parser.parse_args()
    return args


BUILD_OPTION_DEFAULTS = {
    'faces': 'enumerate', 'seed': 0, 'duplicate_rmsd': 0.25, 'no_screen': False,
    'no_joint_rotation': False, 'max_gap': 6.0, 'pool_factor': 4, 'refine': 'rigid',
    'r0_xy': 0.5, 'k_xy': 50.0, 'ceiling_margin': 1.0,
    'gravity': None, 'compression_steps': None,       # None: src/constants.py
    'r0_ca': 1.0, 'k_ca': 50.0, 'r0_func': 1.0, 'k_func': 50.0,
}


def apply_build_options(args, config, argv=None):
    """Let the yaml's ``build_options`` section override the parser defaults.

    The parser carries the real defaults, so ``parse_arguments()`` alone gives
    a complete, valid configuration (faces=enumerate, refine=rigid, ...).  A
    value from the yaml replaces the default only for options that were not
    typed on the command line; a typed flag always wins.  This lets a front
    end that only writes the yaml set every build option, and keeps the
    behaviour of any caller that never reads the yaml section.
    """
    import sys as _sys
    argv = list(_sys.argv[1:] if argv is None else argv)
    typed = {a.split('=', 1)[0].lstrip('-') for a in argv if a.startswith('--')}
    opts = config.get('build_options') or {}
    unknown = sorted(set(opts) - set(BUILD_OPTION_DEFAULTS))
    if unknown:
        print(f"  ! build_options: unknown keys ignored: {', '.join(unknown)}")
    src = {}
    for key, dflt in BUILD_OPTION_DEFAULTS.items():
        if key in typed:
            src[key] = 'cli'
            continue
        if key in opts:
            val = opts[key]
            if key == 'gravity':
                val = None if val is None else float(val)
            elif key == 'compression_steps':
                val = None if val is None else int(val)
            elif isinstance(dflt, bool):
                val = bool(val)
            elif isinstance(dflt, float):
                val = float(val)
            elif isinstance(dflt, int):
                val = int(val)
            setattr(args, key, val)
            src[key] = 'yaml'
        else:
            src[key] = 'default'
    if args.faces not in ('enumerate', 'legacy'):
        raise ValueError(f"build_options.faces must be enumerate or legacy, got {args.faces!r}")
    if args.refine not in ('rigid', 'atom', 'auto'):
        raise ValueError(f"build_options.refine must be rigid, atom or auto, got {args.refine!r}")
    print("\nBuild options: " + ", ".join(
        f"{k}={getattr(args, k)}" + (f" ({src[k]})" if src[k] != 'default' else '')
        for k in BUILD_OPTION_DEFAULTS))
    return args


def final_refine_mode(args, sugars, has_peptide):
    """The REFINE engine a system will get: auto means rigid when there are
    sugars and no peptide, atom otherwise; a system without sugars has nothing
    to keep rigid and always uses atom."""
    mode = args.refine
    if mode == "auto":
        mode = "rigid" if (sugars and not has_peptide) else "atom"
    if mode == "rigid" and not sugars:
        mode = "atom"
    return mode


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Main pipeline execution - generates N independent optimized polymers."""

    timer = PipelineTimer()
    pipeline_start = time.perf_counter()

    # ========================================================================
    # SETUP
    # ========================================================================
    args = parse_arguments()
    config = lpf.load_config(args.input_file)
    args = apply_build_options(args, config)
    if config.get('orientation_constraints'):
        print("  ! orientation_constraints (flat / perpendicular) is no longer supported and is "
              "ignored; set orientations with use_fixed_orientation + orientation_csv_path")

    # Extract configuration parameters
    sugars = config.get('sugars', {})
    num_conformers = config.get('conformer_parameters', {}).get('num_conformers', 20)
    max_keep = config.get('conformer_parameters', {}).get('max_keep', 3)
    conformers_selection = config.get('conformer_selection', {}).get('strategy', 'lowest_energy')
    base_name = os.path.splitext(os.path.basename(config['sxm_file']))[0]
    circles, brightness = lpf.load_circle_data(config['circle_input_path'])
    # [n] in a direction entry is row n of the coordinates CSV: look it up once
    # here so every later step (assembly, face screening, joint rotation) gets
    # the point itself.
    if config.get('direction'):
        config['direction'] = resolve_direction_targets(config['direction'], circles)

    stm_npz_path = config.get('stm_grid_path', None)
    if stm_npz_path is not None and os.path.exists(stm_npz_path):
        print(f"\n✓ Found STM grid: {stm_npz_path}")
    else:
        if stm_npz_path is not None:
            print(f"\n⚠ STM grid path provided but not found: {stm_npz_path}")
        else:
            print(f"\n⚠ No STM grid found, using fallback gravity")
        stm_npz_path = None

    print("="*70)
    print("LPS STRUCTURE BUILDING AND OPTIMIZATION PIPELINE")
    print(f"GENERATING {args.n_polymers} INDEPENDENT POLYMERS")
    print("="*70)
    print(f"\nConfiguration:      {args.input_file}")
    print(f"Base output name:   {base_name}")
    print(f"Conformer strategy: {conformers_selection}")
    print(f"Alignment iters:    {args.iterations}")
    print(f"Number of polymers: {args.n_polymers}")
    print(f"STM grid:           {stm_npz_path or 'not provided (fallback gravity)'}")

    # ========================================================================
    # PHASE 1: MONOMER BUILDING (SHARED - done once)
    # ========================================================================

    print("\n" + "="*70)
    print("PHASE 1: MONOMER BUILDING (shared for all polymers)")
    print("="*70)

    if sugars:
        with timer.section("Phase 1: Monomer Building (shared)", level=0):
            monomer_data_path = config.get('monomer_data_path')
            if monomer_data_path:
                # The GUI's monomer geometry: conformer generation is skipped, so the
                # CSV orientations apply to exactly the conformers the GUI placed.
                with timer.section("  Load monomer data (no conformer generation)", level=1):
                    monomer_data, conformers = lpf.load_monomer_data(
                        monomer_data_path, sugars, config['experimental_positions'],
                        base_dir=os.path.dirname(os.path.abspath(args.input_file)))
            else:
                with timer.section("  Conformer generation", level=1):
                    conformers = lpf.generate_conformers(sugars, num_conformers, max_keep)
                with timer.section("  Conformer analysis", level=1):
                    lpf.analyze_conformers(conformers)
                with timer.section("  Monomer data extraction", level=1):
                    monomer_data = lpf.extract_monomer_data(conformers)
            with timer.section("  Translation to experimental positions", level=1):
                translated_conformers, carbon_vectors = lpf.translate_conformers_to_positions(
                    monomer_data, config['experimental_positions'], circles
                )
            with timer.section("  Build molecule dict", level=1):
                molecule_data_dict, mol_name_to_conformer = lpf.build_molecule_dict(
                    translated_conformers, config['experimental_positions'],
                    conformers_selection, brightness
                )
            with timer.section("  User defined orientations", level=1):
                # use_fixed_orientation + orientation_csv_path in the yaml: the
                # listed sugars take the user's rotation instead of QUEST.
                lpf.apply_defined_orientations(
                    config, molecule_data_dict, translated_conformers,
                    base_dir=os.path.dirname(os.path.abspath(args.input_file)))
            with timer.section("  Pickle molecule data", level=1):
                output_file = f'{base_name}_molecule_data.pkl'
                with open(output_file, 'wb') as f:
                    pickle.dump(molecule_data_dict, f)
                print(f"\n✓ Exported molecule_data_dict to: {output_file}")
                print(f"  This file can be reused for re-optimization of any polymer")
    else:
        conformers = {}
        molecule_data_dict = {}
        mol_name_to_conformer = {}

    # Directions: carbons aimed at points (coordinate entries of `direction`).
    # They are kept through assembly, joint rotation and REFINE with a free
    # wobble; one that cannot be met is flagged, never a reason to drop a polymer.
    directions = lpf.config_directions(config) if sugars else []
    if directions:
        print("\n" + "="*70)
        print("DIRECTIONS")
        print("="*70)
        for w in validate_directions(directions, molecule_data_dict):
            print(f"  ! {w}")
        for d in directions:
            t = d['target']
            print(f"  {d['name']:<16} -> ({t[0]:.2f}, {t[1]:.2f}, {t[2]:.2f}) A")

    # ========================================================================
    # GENERATE N INDEPENDENT POLYMERS
    # ========================================================================

    all_polymer_results = []

    # ------------------------------------------------------------------------
    # Face states: one per polymer, so polymers differ structurally
    # ------------------------------------------------------------------------
    face_states = None
    face_mol_order = []
    assembled_coords = []          # (polymer_idx, label, coords) for duplicate checks
    state_log = []                 # (label, status, polymer_idx, worst_gap, reason)
    rigid_log = []                 # (polymer_idx, label, rigid REFINE report)
    direction_log = []             # (polymer_idx, label, {name: angle after assembly},
                                   #  {name: angle after joint rotation}, REFINE rows)
    lipid_log = []                 # (polymer_idx, label, lipid info, before, after)
    if sugars and args.faces == "enumerate":
        face_mol_order, face_states, screening = lpf.plan_face_states(
            molecule_data_dict, config, args.n_polymers, seed=args.seed,
            pool_factor=args.pool_factor, screen=not args.no_screen)
        print("\n" + "="*70)
        print("FACE STATES")
        print("="*70)
        print(f"  Monomer order: {' '.join(face_mol_order)}   ('0' = face +1 up, '1' = face -1 up)")
        if screening is not None:
            n_valid = 1
            for m in face_mol_order:
                n_valid *= len(screening.get(m, {'valid': [1, -1]})['valid'])
            print(f"  Face pre screen: {n_valid} of {2 ** len(face_mol_order)} states possible")
            for m in face_mol_order:
                sc = screening.get(m)
                if sc and sc['note'] in ('face fixed by layout', 'neither face fits',
                                         'directions conflict'):
                    face = ''.join('0' if f == 1 else '1' for f in sc['valid'])
                    best = sc.get('direction_best') or {}
                    dir_note = (f"; best direction angle face0 {best[1]:.0f} deg, face1 "
                                f"{best[-1]:.0f} deg" if best else "")
                    print(f"    {m}: {sc['note']} (allowed {face}; slack face0 "
                          f"{sc['slack'][1]:+.2f} A, face1 {sc['slack'][-1]:+.2f} A{dir_note})")
            clash = [m for m in face_mol_order
                     if screening.get(m, {}).get('note') == 'directions conflict']
            if clash:
                print(f"  ! Directions conflict: {', '.join(clash)} cannot meet all their "
                      f"directions in either face. Both faces are built as close as possible "
                      f"and the directions are flagged; check the carbon and point of each "
                      f"direction on these sugars.")
            far = [m for m in face_mol_order
                   if screening.get(m, {}).get('note') == 'neither face fits']
            if far:
                print(f"  ! Layout check: {', '.join(far)} cannot close a linkage in either face "
                      f"(the circles are further apart than the rigid templates reach by the "
                      f"slack above). Such linkages are built with a long bond, accepted up to "
                      f"max_gap = {args.max_gap:.1f} A C...C, and reported as stretch; REFINE then "
                      f"shares the error between the bond and the xy positions (k_xy).")
        if len(face_states) < args.n_polymers:
            print(f"  Only {len(face_states)} possible face states; "
                  f"generating at most {len(face_states)} polymers instead of {args.n_polymers}")
            args.n_polymers = len(face_states)
        print(f"  {len(face_states)} states queued for {args.n_polymers} polymers")

    attempts = face_states if face_states else [None] * args.n_polymers
    n_accepted = 0

    for face_state in attempts:
        if n_accepted >= args.n_polymers:
            break
        polymer_idx = n_accepted + 1
        counted = face_state is None       # legacy polymers always use their slot
        if counted:
            n_accepted += 1

        print("\n" + "#"*70)
        print(f"# POLYMER {polymer_idx}/{args.n_polymers}")
        print("#"*70)

        name = f"{base_name}_p{polymer_idx}"
        tag = f"P{polymer_idx}"
        face_label = (lpf.building_chain.face_state_label(face_state, face_mol_order)
                      if face_state is not None else '')

        try:
            with timer.section(f"{tag} total", level=1):

                # ============================================================
                # PHASE 2: STRUCTURE ASSEMBLY
                # ============================================================

                print("\n" + "="*70)
                print(f"PHASE 2: STRUCTURE ASSEMBLY - Polymer {polymer_idx}")
                print("="*70)

                with timer.section(f"{tag} Phase 2: Structure Assembly", level=2):
                    if sugars:
                        with timer.section(f"{tag}   Chain building (rotation/alignment)", level=3):
                            chain_dict, bonds_glyco, sorted_linkages, joint_report = lpf.build_glycan_chain(
                                molecule_data_dict, config, args.iterations,
                                face_state=face_state,
                                seed=args.seed * 1000 + len(state_log) + 1,
                                joint_rotation=not args.no_joint_rotation,
                                max_gap=args.max_gap,
                                return_report=True
                            )
                            if face_state is not None:
                                label = lpf.building_chain.face_state_label(face_state, face_mol_order)
                                if joint_report is not None and not joint_report['valid']:
                                    print(f"\n  Face state {label} REJECTED: {joint_report['reason']}"
                                          f" -- trying the next state")
                                    state_log.append((label, 'rejected', '', joint_report['worst_gap'],
                                                      joint_report['reason']))
                                    continue
                                state_log.append((label, 'accepted', polymer_idx,
                                                  joint_report['worst_gap'] if joint_report else '',
                                                  'ok'))
                                n_accepted += 1
                                counted = True
                                got = {m: lpf.building_chain.face_sign(chain_dict[m])
                                       for m in face_mol_order if m in chain_dict}
                                got_label = ''.join('1' if got.get(m, 1) == -1 else '0'
                                                    for m in face_mol_order)
                                print(f"\n  Face state requested {label}, assembled {got_label}"
                                      + ("" if got_label == label else "   <-- MISMATCH"))
                                coords = lpf.chain_coordinates(chain_dict, face_mol_order)
                                for prev_idx, prev_label, prev in assembled_coords:
                                    if prev.shape == coords.shape:
                                        rmsd = float(np.sqrt(((prev - coords) ** 2).sum(axis=1).mean()))
                                        if rmsd < args.duplicate_rmsd:
                                            print(f"  WARNING: polymer {polymer_idx} ({label}) is within "
                                                  f"{rmsd:.2f} A of polymer {prev_idx} ({prev_label}): "
                                                  f"near duplicate")
                                assembled_coords.append((polymer_idx, label, coords))
                        dir_assembly, dir_joint = {}, {}
                        if directions:
                            if joint_report is not None:
                                dir_assembly = {r['name']: r['angle_start']
                                                for r in joint_report['directions']}
                                dir_joint = {r['name']: r['angle'] for r in joint_report['directions']}
                            else:
                                dir_assembly = direction_angles(chain_dict, directions)
                        with timer.section(f"{tag}   Phosphate linkages", level=3):
                            phosphate_bonds_with_names, unbonded_monomers = lpf.add_phosphate_linkages(
                                config, molecule_data_dict, chain_dict
                            )
                        with timer.section(f"{tag}   PEtN modifications", level=3):
                            petn_linkages = lpf.add_petn_modifications(config, chain_dict, circles)
                        with timer.section(f"{tag}   Lipid chain building", level=3):
                            all_lipids = lpf.add_lipid_chains(
                                config, lpf.lipid_source_dict(molecule_data_dict, chain_dict,
                                                              unbonded_monomers), circles)
                    else:
                        chain_dict = {}
                        bonds_glyco = []
                        sorted_linkages = []
                        phosphate_bonds_with_names = []
                        unbonded_monomers = {}
                        petn_linkages = []
                        all_lipids = []

                    with timer.section(f"{tag}   Peptide building", level=3):
                        # The rigid REFINE gets rigid residues (3D, L kept,
                        # Calpha on its circle); the atom REFINE keeps the
                        # previous flattened placement it was tuned for.
                        placement = ('rigid_residues'
                                     if final_refine_mode(args, sugars, 'peptide' in config) == 'rigid'
                                     else 'legacy')
                        peptide_data = lpf.build_peptide(config, circles, placement=placement)
                        if peptide_data is not None and not getattr(args, '_peptide_checked', False):
                            args._peptide_checked = True
                            bonded = {}
                            for bd in config.get('peptide_bonds') or []:
                                s_name, ridx = ((bd['sugar_mol'], bd['residue_index'])
                                                if isinstance(bd, dict) else (bd[0], bd[3]))
                                if s_name in chain_dict and chain_dict[s_name].get('COM') is not None:
                                    bonded[int(ridx)] = (s_name, chain_dict[s_name]['COM'])
                            from src.rotation_optimization.rigid_refine.peptide import (
                                check_peptide_input)
                            check_peptide_input(peptide_data['experimental_data'], bonded,
                                                r0_ca=args.r0_ca, r0_func=args.r0_func)

                    with timer.section(f"{tag}   Peptide linkages", level=3):
                        peptide_linkages = lpf.create_peptide_linkages(
                            config, peptide_data, chain_dict
                        )
                # ============================================================
                # PHASE 3: EXPORT
                # ============================================================

                print("\n" + "="*70)
                print(f"PHASE 3: EXPORT - Polymer {polymer_idx}")
                print("="*70)

                with timer.section(f"{tag} Phase 3: Export", level=2):

                    with timer.section(f"{tag}   Structure export (SDF)", level=3):
                        if sugars:
                            if peptide_data is not None:
                                final_no_h, enforced_atoms, residue_index = lpf.export_structure(
                                    chain_dict, mol_name_to_conformer, bonds_glyco,
                                    [tuple(link) for link in config.get('glycosidic_bonds', [])],
                                    phosphate_bonds_with_names, petn_linkages, all_lipids,
                                    unbonded_monomers, conformers, peptide_data, peptide_linkages,
                                    name, conformers_selection
                                )
                            else:
                                final_no_h, residue_index = lpf.export_structure(
                                    chain_dict, mol_name_to_conformer, bonds_glyco,
                                    [tuple(link) for link in config.get('glycosidic_bonds', [])],
                                    phosphate_bonds_with_names, petn_linkages, all_lipids,
                                    unbonded_monomers, conformers, peptide_data, peptide_linkages,
                                    name, conformers_selection
                                )
                                enforced_atoms = []
                        else:
                            # pure cyclic peptide, no sugars
                            from rdkit import Chem
                            final_no_h = peptide_data['rdkit_mol']
                            enforced_atoms = []
                            residue_index = None
                            Chem.MolToPDBFile(final_no_h, f"{name}_cyclic_peptide.pdb")
                            print(f"  Saved: {name}_cyclic_peptide.pdb")

                    with timer.section(f"{tag}   Lipid tail index extraction", level=3):
                        lipid_tail_indices = []
                        # lipid_tail_indices = lpf.extract_lipid_tail_indices(
                        #     final_no_h, molecule_data_dict)
                        petn_n_indices = lpf.extract_petn_nitrogen_indices(
                            final_no_h, petn_linkages)
                        if petn_n_indices:
                            lipid_tail_indices = list(set(lipid_tail_indices + petn_n_indices))


                # ============================================================
                # PHASE 4: OPTIMIZATION
                # ============================================================

                print("\n" + "="*70)
                print(f"PHASE 4: OPTIMIZATION - Polymer {polymer_idx}")
                print("="*70)

                with timer.section(f"{tag} Phase 4: Optimization", level=2):

                    with timer.section(f"{tag}   H addition + ring detection", level=3):
                        final_with_h, pyranose_rings_no_h = lpf.prepare_structure_for_optimization(
                            final_no_h, name, conformers_selection
                        )
                        # use stored linker ring indices directly — no position matching needed
                        if not sugars and peptide_data is not None and \
                           'linker_ring_indices' in peptide_data:
                            lipid_tail_indices = peptide_data['linker_ring_indices']
                            print(f"  Freezing {len(lipid_tail_indices)} linker ring atoms (phenyl + oxadiazole)")

                    with timer.section(f"{tag}   Gather fixed atoms", level=3):
                        fixed_atoms, torsion_constraints = lpf.gather_fixed_atoms(
                            peptide_data, enforced_atoms, lipid_tail_indices,
                            mol=final_with_h
                        )
                        # PEtN nitrogens stay fixed in ALL phases (linker freeze is
                        # handled inside gather_fixed_atoms; lipids remain free).
                        if petn_n_indices:
                            fixed_atoms = list(set(fixed_atoms + petn_n_indices))
                        reference_normals = None

                    refine_mode = args.refine
                    if refine_mode == "auto":
                        # Rigid whenever there are sugars; a peptide goes to the atom
                        # level path (linker rings frozen, trans amide restraints).
                        refine_mode = "rigid" if (sugars and peptide_data is None) else "atom"
                        if sugars and peptide_data is not None:
                            print("  (auto: peptide present, atom level REFINE)")
                    if refine_mode == "rigid" and not sugars:
                        # Nothing to keep rigid (pure peptide): the rigid engine would
                        # find no bead.
                        print("  (no sugars in this system: atom level REFINE)")
                        refine_mode = "atom"
                    elif refine_mode == "rigid" and peptide_data is not None:
                        print("  (rigid REFINE with a peptide: each Calpha and functional "
                              "point held near its circle, residues kept L, linker ring "
                              "atoms stay fixed)")
                    print(f"\n  REFINE mode: {refine_mode}")

                    if refine_mode == "rigid":
                        # No check_and_fix_geometry here: fix_overlapping_atoms moves
                        # atoms, and the rigid path must start from the templates.
                        if args.debug_checkpoints:
                            from src.rotation_optimization.md.utils import save_molecule
                            save_molecule(final_with_h,
                                          f"{name}_{conformers_selection}_pre_refine",
                                          file_format='sdf')
                            print(f"  Saved: {name}_{conformers_selection}_pre_refine.sdf")
                        with timer.section(f"{tag}   Rigid body REFINE", level=3):
                            from src.rotation_optimization.rigid_refine import (
                                refine_structure, RigidRefineConfig)
                            rigid_kw = {}
                            if args.gravity is not None:
                                rigid_kw['gravity'] = args.gravity
                            if args.compression_steps is not None:
                                rigid_kw['compression_steps'] = args.compression_steps
                            rigid_cfg = RigidRefineConfig(
                                r0_xy=args.r0_xy, k_xy=args.k_xy,
                                ceiling_margin=args.ceiling_margin,
                                r0_ca=args.r0_ca, k_ca=args.k_ca,
                                r0_func=args.r0_func, k_func=args.k_func, **rigid_kw)
                            optimized_mol, rigid_report = refine_structure(
                                final_with_h, final_no_h, chain_dict,
                                [tuple(link) for link in config.get('glycosidic_bonds', [])],
                                fixed_atoms=fixed_atoms, config=rigid_cfg,
                                pins=lpf.lipid_pins(final_with_h, all_lipids),
                                directions=directions,
                                peptide=(peptide_data['experimental_data']
                                         if peptide_data is not None else None))
                            pep_rep = rigid_report.get('peptide')
                            success = (rigid_report['max_rigid_rmsd'] < 1e-6
                                       and rigid_report['faces_kept']
                                       and (pep_rep is None
                                            or pep_rep['n_D'] + pep_rep['n_flat'] == 0))
                            if pep_rep is not None and pep_rep['n_D'] + pep_rep['n_flat']:
                                print(f"  ! {pep_rep['n_D']} residue(s) ended as D amino acids and "
                                      f"{pep_rep['n_flat']} with a flat Calpha: polymer marked "
                                      f"as failed")
                            rigid_log.append((polymer_idx, face_label, rigid_report))
                            if directions:
                                direction_log.append((polymer_idx, face_label, dir_assembly,
                                                      dir_joint, rigid_report['directions']))
                    else:
                        with timer.section(f"{tag}   Geometry check/fix", level=3):
                            final_with_h = lpf.check_and_fix_geometry(final_with_h)

                        with timer.section(f"{tag}   Ring COM extraction", level=3):
                            initial_ring_coms = lpf.extract_initial_ring_coms_from_monomers(
                                molecule_data_dict,
                                final_no_h,
                                pyranose_rings_no_h
                            )

                        with timer.section(f"{tag}   Force field optimization (total)", level=3):
                            optimized_mol, success = lpf.run_optimization(
                                final_with_h, fixed_atoms, reference_normals,
                                name, conformers_selection, molecule_data_dict,
                                lipid_tail_indices,
                                pyranose_rings_no_h=pyranose_rings_no_h,
                                initial_ring_coms=initial_ring_coms,
                                stm_npy_path=stm_npz_path,
                                enable_phase1_kicks=args.phase1_kicks,
                                torsion_constraints=torsion_constraints,
                                save_debug_checkpoints=args.debug_checkpoints
                            )

                    if all_lipids:
                        for info in lpf.lipid_atoms(final_with_h, all_lipids):
                            after = (lpf.lipid_geometry(optimized_mol, info)
                                     if optimized_mol is not None
                                     and optimized_mol.GetNumAtoms() == final_with_h.GetNumAtoms()
                                     else None)
                            lipid_log.append((polymer_idx, face_label, info,
                                              lpf.lipid_geometry(final_with_h, info), after))

                    with timer.section(f"{tag}   Save results", level=3):
                        lpf.save_optimization_results(
                            final_with_h, optimized_mol, success,
                            name, conformers_selection, residue_index,
                            save_debug_checkpoints=args.debug_checkpoints
                        )

            # Store results
            all_polymer_results.append({
                'polymer_id': polymer_idx,
                'name': name,
                'success': success,
                'chain_dict': chain_dict,
                'final_no_h': final_no_h,
                'optimized_mol': optimized_mol
            })

            print(f"\n✓ Polymer {polymer_idx} complete: {'SUCCESS' if success else 'PARTIAL'}")

        except Exception as e:
            if not counted:                # a crashed build still uses its slot
                n_accepted += 1
            print(f"\n✗ ERROR in Polymer {polymer_idx}: {e}")
            import traceback
            traceback.print_exc()

            all_polymer_results.append({
                'polymer_id': polymer_idx,
                'name': name,
                'success': False,
                'error': str(e)
            })

    if lipid_log:
        path = f"{base_name}_lipids.csv"
        keys = ('anchor_bond', 'cc_min', 'cc_max', 'ccc_min', 'ccc_max',
                'z_min', 'z_max', 'tail_z_spread', 'mid_off', 'tip_off')
        fmt = lambda v: '' if v is None else f"{v:.3f}"
        with open(path, "w") as fh:
            fh.write("polymer,face_state,lipid,linkage,branched,n_requested,n_used,"
                     + ",".join(f"{k}_built" for k in keys) + ","
                     + ",".join(f"{k}_refined" for k in keys) + "\n")
            for pidx, label, info, before, after in lipid_log:
                fh.write(f"{pidx},{label},\"{info['label']}\",{info['linkage']},"
                         f"{int(info['branched'])},{info['n_requested'] or 'auto'},{info['n_used']},"
                         + ",".join(fmt(before[k]) for k in keys) + ","
                         + ",".join(fmt(after[k] if after else None) for k in keys) + "\n")
        print(f"\nLipid geometry (built and after REFINE) -> {path}")
        for pidx, label, info, before, after in lipid_log:
            g = after or before
            pts = " ".join(f"{w} {g[k]:.2f} A" for w, k in (('mid', 'mid_off'), ('tip', 'tip_off'))
                           if g[k] is not None)
            print(f"  polymer {pidx} {info['label']}: carbons {info['n_used']} "
                  f"(asked {info['n_requested'] or 'auto'}), bond {g['anchor_bond']:.2f} A, "
                  f"C-C {g['cc_min']:.2f}..{g['cc_max']:.2f} A, C-C-C "
                  f"{g['ccc_min']:.0f}..{g['ccc_max']:.0f} deg, tail z spread "
                  f"{g['tail_z_spread']:.2f} A, off point: {pts}")

    if rigid_log:
        path = f"{base_name}_rigid_refine.csv"
        with open(path, "w") as fh:
            fh.write("polymer,face_state,rigid_ok,faces_kept,mmff_energy_kcal,mmff_energy_before,"
                     "worst_linkage_stretch_A,max_xy_drift_A,thickness_A,seconds,"
                     "max_ca_drift_A,max_func_drift_A,d_residues,flat_calpha_residues,"
                     "longest_peptide_bond_A,worst_omega_dev_deg,worst_direction_deg\n")
            for pidx, label, rep in rigid_log:
                stretch = max((r['stretch'] for r in rep['linkages']), default=0.0)
                drift = max((r['xy_drift'] for r in rep['beads']), default=0.0)
                pep = rep.get('peptide')
                if pep is None:
                    pep_cols = ",,,,,"
                else:
                    fd = pep['max_func_drift']
                    pep_cols = (f"{pep['max_ca_drift']:.3f},{'' if fd is None else f'{fd:.3f}'},"
                                f"{pep['n_D']},{pep['n_flat']},{pep['longest_bond']:.3f},"
                                f"{pep['worst_omega_dev']:.1f}")
                fh.write(f"{pidx},{label},{int(rep['max_rigid_rmsd'] < 1e-6)},"
                         f"{int(rep['faces_kept'])},{rep['energy_mmff']:.2f},"
                         f"{rep['energy_mmff_before']:.2f},{stretch:.3f},{drift:.3f},"
                         f"{max(rep['thickness']):.2f},{rep['run']['seconds']:.1f},{pep_cols},"
                         + (f"{rep['worst_direction']:.1f}" if rep.get('directions') else "")
                         + "\n")
        if any(rep.get('peptide') for _, _, rep in rigid_log):
            pep_path = f"{base_name}_peptide.csv"
            with open(pep_path, "w") as fh:
                fh.write("polymer,face_state,residue,aa,ca_drift_start_A,ca_drift_A,"
                         "func_point,func_drift_start_A,func_drift_A,hand,calpha_volume_A3,"
                         "ca_z_A\n")
                for pidx, label, rep in rigid_log:
                    pep, pep0 = rep.get('peptide'), rep.get('peptide_start')
                    if not pep:
                        continue
                    for r, r0 in zip(pep['residues'], pep0['residues']):
                        fs = '' if r0['func_drift'] is None else f"{r0['func_drift']:.3f}"
                        fe = '' if r['func_drift'] is None else f"{r['func_drift']:.3f}"
                        fh.write(f"{pidx},{label},{r['residue']},{r['aa']},{r0['ca_drift']:.3f},"
                                 f"{r['ca_drift']:.3f},{r['func_kind'] or ''},{fs},{fe},"
                                 f"{r['hand'] or ''},"
                                 f"{'' if r['volume'] is None else format(r['volume'], '.2f')},"
                                 f"{r['z']:.2f}\n")
            print(f"Peptide per residue (Calpha and functional drift, hand) -> {pep_path}")
        state_path = f"{base_name}_rigid_state.csv"
        with open(state_path, "w") as fh:
            fh.write("polymer,face_state,bead,com_x,com_y,com_z,qx,qy,qz,qw,"
                     "refine_qx,refine_qy,refine_qz,refine_qw\n")
            for pidx, label, rep in rigid_log:
                for r in rep.get('state', []):
                    c, q, rq = r['com'], r['quaternion'], r['refine_quaternion']
                    fh.write(f"{pidx},{label},{r['bead']},{c[0]:.4f},{c[1]:.4f},{c[2]:.4f},"
                             f"{q[0]:.6f},{q[1]:.6f},{q[2]:.6f},{q[3]:.6f},"
                             f"{rq[0]:.6f},{rq[1]:.6f},{rq[2]:.6f},{rq[3]:.6f}\n")
        print(f"\nRigid REFINE summary -> {path}")
        print(f"Rigid body state (COM + quaternion per sugar) -> {state_path}")
        for pidx, label, rep in rigid_log:
            pep = rep.get('peptide')
            pep_s = ''
            if pep is not None:
                fd = pep['max_func_drift']
                pep_s = (f", peptide: Calpha max {pep['max_ca_drift']:.2f} A"
                         + ('' if fd is None else f", functional max {fd:.2f} A")
                         + f", {pep['n_D']} D, {pep['n_flat']} flat, longest bond "
                         f"{pep['longest_bond']:.2f} A")
            print(f"  polymer {pidx} {label}: MMFF {rep['energy_mmff']:.1f} kcal/mol, "
                  f"faces kept {rep['faces_kept']}, worst stretch "
                  f"{max((r['stretch'] for r in rep['linkages']), default=0.0):+.3f} A{pep_s}")

    if direction_log:
        path = f"{base_name}_directions.csv"
        targets = {d['name']: d for d in directions}
        n_flag = 0
        with open(path, "w") as fh:
            fh.write("polymer,face_state,direction,sugar,carbon,target_x,target_y,target_z,"
                     "angle_assembly_deg,angle_joint_deg,angle_refine_deg,flagged\n")
            for pidx, label, a_asm, a_joint, refine_rows in direction_log:
                a_ref = {r['name']: r['angle'] for r in refine_rows}
                for name, d in targets.items():
                    final = a_ref.get(name, a_joint.get(name, a_asm.get(name)))
                    flagged = final is not None and final > DIRECTION_FLAG_DEG
                    n_flag += int(flagged)
                    cells = [a_asm.get(name), a_joint.get(name), a_ref.get(name)]
                    t = d['target']
                    fh.write(f"{pidx},{label},{name},{d['sugar']},{d['carbon']},"
                             f"{t[0]:.3f},{t[1]:.3f},{t[2]:.3f},"
                             + ",".join('' if c is None else f"{c:.1f}" for c in cells)
                             + f",{int(flagged)}\n")
        print(f"\nDirections (angle seen from above, flagged above {DIRECTION_FLAG_DEG:.0f} deg) "
              f"-> {path}")
        for pidx, label, a_asm, a_joint, refine_rows in direction_log:
            for r in refine_rows:
                print(f"  polymer {pidx} {label} {r['name']:<16} assembly "
                      f"{a_asm.get(r['name'], float('nan')):5.1f}, joint "
                      f"{a_joint.get(r['name'], float('nan')):5.1f}, REFINE {r['angle']:5.1f} deg"
                      + ("  FLAGGED" if r['flagged'] else ""))
        if n_flag:
            print(f"  {n_flag} direction(s) could not be met; those polymers are built as close as "
                  f"possible and flagged")

    if state_log:
        with open(f"{base_name}_face_states.csv", "w") as fh:
            fh.write("try,label,status,polymer,worst_linkage_CC_A,reason\n")
            for i, (label, status, pidx, gap, reason) in enumerate(state_log, 1):
                gap_s = f"{gap:.3f}" if isinstance(gap, float) else gap
                fh.write(f"{i},{label},{status},{pidx},{gap_s},{reason}\n")
        n_rej = sum(1 for r in state_log if r[1] == 'rejected')
        print(f"\nFace states: {len(state_log) - n_rej} accepted, {n_rej} rejected "
              f"-> {base_name}_face_states.csv")
        if n_accepted < args.n_polymers:
            print(f"  WARNING: only {n_accepted} of {args.n_polymers} requested polymers found a "
                  f"valid face state (raise --pool_factor or check the layout)")

    # ========================================================================
    # SUMMARY
    # ========================================================================

    print("\n" + "="*70)
    print("ALL POLYMERS COMPLETE!")
    print("="*70)

    successful = [p for p in all_polymer_results if p.get('success', False)]
    partial = [p for p in all_polymer_results if not p.get('success', False) and 'error' not in p]
    failed = [p for p in all_polymer_results if 'error' in p]

    print(f"\nResults:")
    print(f"  Successful: {len(successful)}/{args.n_polymers}")
    print(f"  Partial:    {len(partial)}/{args.n_polymers}")
    print(f"  Failed:     {len(failed)}/{args.n_polymers}")

    print(f"\nOutput files generated:")
    for result in all_polymer_results:
        if 'error' not in result:
            name = result['name']
            success = result['success']
            print(f"\n  Polymer {result['polymer_id']}:")
            print(f"    - {name}_{conformers_selection}_pre_opt.sdf (with H)")
            if success:
                print(f"    - {name}_{conformers_selection}_optimized.sdf (OPTIMIZED ✓)")
            else:
                print(f"    - {name}_{conformers_selection}_partial.sdf (partial)")
        else:
            print(f"\n  Polymer {result['polymer_id']}: FAILED - {result['error']}")

    # ========================================================================
    # TIMING REPORTS
    # ========================================================================

    timer.report()
    timer.polymer_summary(args.n_polymers)

    total_elapsed = time.perf_counter() - pipeline_start
    print(f"\n  Wall clock total: {timer._fmt(total_elapsed)}")

    print("\n" + "="*70)
    print(f"PIPELINE COMPLETE - {len(successful)} optimized polymers generated")
    print("="*70)


if __name__ == "__main__":
    main()