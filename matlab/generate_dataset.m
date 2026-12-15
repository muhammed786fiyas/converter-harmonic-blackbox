function generate_dataset(config_file, n_trial)
% GENERATE_DATASET  Run all scenarios and save raw windows in batches.
%   generate_dataset(cfg_file)       full run, saves ../data/raw/batch_001.mat, ...
%                                    Re-running skips batches already on disk.
%   generate_dataset(cfg_file, 10)   trial: first 10 scenarios only, saves
%                                    ../data/raw/trial.mat (ignored by Python).
% cfg_file defaults to ../data/config.json, written from params.yaml by
% python/0-export_config.py. Run from the matlab folder.

MODEL = 'harmonic_rectifier';
OUT_DIR = fullfile('..', 'data', 'raw');

if nargin < 1
    config_file = fullfile('..', 'data', 'config.json');
end
if nargin < 2
    n_trial = 0;
end
cfg = jsondecode(fileread(config_file));
L_LEVELS = cfg.data.L_up_uH(:)' * 1e-6;
N_PER_L = cfg.data.n_per_level;
BATCH_SIZE = cfg.data.batch_size;
SEED = cfg.data.seed;
if ~exist(OUT_DIR, 'dir')
    mkdir(OUT_DIR);
end

% Draw every scenario up front with a fixed seed, so a resumed run
% simulates exactly the same scenarios as the first attempt.
rng(SEED);
L_list = repelem(L_LEVELS, N_PER_L);
L_list = L_list(randperm(numel(L_list)));   % mix L levels across batches
n_total = numel(L_list);
scen = cell(1, n_total);
for k = 1:n_total
    scen{k} = sample_scenario(L_list(k), cfg.data);
end
fprintf('Drew %d scenarios (%d per L level)\n', n_total, N_PER_L);

load_system(MODEL);

if n_trial > 0
    out_file = fullfile(OUT_DIR, 'trial.mat');
    run_batch(scen, 1:n_trial, MODEL, cfg.sim, out_file);
    return;
end

n_batches = ceil(n_total / BATCH_SIZE);
t_start = tic;
for b = 1:n_batches
    out_file = fullfile(OUT_DIR, sprintf('batch_%03d.mat', b));
    if exist(out_file, 'file')
        fprintf('Batch %d of %d already on disk, skipping\n', b, n_batches);
        continue;
    end
    ids = (b - 1) * BATCH_SIZE + 1 : min(b * BATCH_SIZE, n_total);
    run_batch(scen, ids, MODEL, cfg.sim, out_file);
    fprintf('Elapsed %.1f min\n', toc(t_start) / 60);
end
fprintf('Done: %d batches in %s\n', n_batches, OUT_DIR);
end


function run_batch(scen, ids, model, sim_cfg, out_file)
% Simulate the scenarios in ids and save them to one .mat file.
nb = numel(ids);
n_h = numel(scen{1}.H);

scenario_id = ids(:);
ok = false(nb, 1);
L_up = zeros(nb, 1);
R_L = zeros(nb, 1);
thd = zeros(nb, 1);
mag_pct = zeros(nb, n_h);
amp = zeros(nb, n_h);
phase_r = zeros(nb, n_h);
H = scen{1}.H;
v = [];
i_cur = [];
t = [];

t_batch = tic;
for k = 1:nb
    sc = scen{ids(k)};
    L_up(k) = sc.L_up;
    R_L(k) = sc.R_L;
    thd(k) = sc.thd;
    mag_pct(k, :) = sc.mag_pct;
    amp(k, :) = sc.amp;
    phase_r(k, :) = sc.phase_r;

    % One failed run should not stop an overnight job; it is flagged in ok
    try
        res = run_scenario(sc, model, sim_cfg);
    catch err
        fprintf('Scenario %d failed: %s\n', ids(k), err.message);
        continue;
    end

    if isempty(v)
        n_s = numel(res.t);
        v = nan(nb, n_s, 3, 'single');
        i_cur = nan(nb, n_s, 3, 'single');
        t = res.t;
    end
    v(k, :, :) = reshape(res.v, [1 size(res.v)]);
    i_cur(k, :, :) = reshape(res.i, [1 size(res.i)]);
    ok(k) = true;
end

sec_per_run = toc(t_batch) / nb;
save(out_file, 'v', 'i_cur', 't', 'scenario_id', 'ok', 'L_up', 'R_L', ...
    'thd', 'mag_pct', 'amp', 'phase_r', 'H', 'sec_per_run', '-v7');
fprintf('Saved %s: %d of %d ok, %.2f s per scenario\n', out_file, sum(ok), nb, sec_per_run);
end