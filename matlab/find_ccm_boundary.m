function find_ccm_boundary(config_file, step_kw)
% FIND_CCM_BOUNDARY  Load at which the phase current just touches zero
% between its two humps (boundary between pulsed and continuous conduction).
%   find_ccm_boundary()                          sweep 0.4-8.6 kW in 0.05 kW steps
%   find_ccm_boundary('../data/config.json', 0.5) coarse sweep for a quick check
% Pure sinusoidal supply (no voltage harmonics), same Simulink model and
% settings as generate_dataset. For each L_up level the load is swept in
% nominal DC power P_nom = Vdc^2 / R_L. For each run the dip ratio is
% (lowest current between the two humps) / (peak current) in the positive
% half-cycle of i_r: about 0 when the current falls to zero between the humps
% (light load), clearly above 0 when it stays above zero (heavy load). The
% boundary is where the ratio first rises above DIP_THRESHOLD, interpolated
% linearly between sweep points. Writes ../results/tables/ccm_boundary.csv.
% Run from the matlab folder; config.json is written by python/0-export_config.py.

MODEL = 'harmonic_rectifier';
OUT_FILE = fullfile('..', 'results', 'tables', 'ccm_boundary.csv');
P_MIN_KW = 0.4;
P_MAX_KW = 8.6;
DIP_THRESHOLD = 0.01;       % dip above 1 % of the peak counts as continuous
N_PER_PERIOD = 400;         % samples per 50 Hz period after decimation

if nargin < 1
    config_file = fullfile('..', 'data', 'config.json');
end
if nargin < 2
    step_kw = 0.05;
end
cfg = jsondecode(fileread(config_file));
H = cfg.data.harmonics(:)';
V1_PEAK = cfg.data.v1_peak;
L_LEVELS_UH = cfg.data.L_up_uH(:)';
VDC = 3 * sqrt(3) / pi * V1_PEAK;     % ideal bridge DC voltage, about 559 V

p_kw = P_MIN_KW : step_kw : P_MAX_KW;
n_p = numel(p_kw);
n_l = numel(L_LEVELS_UH);

% Pure sine: fundamental only, phase 0
sc.H = H;
sc.amp = zeros(1, numel(H));
sc.amp(H == 1) = V1_PEAK;
sc.phase_r = zeros(1, numel(H));

load_system(MODEL);
fprintf('Sweeping %d loads x %d L_up levels (pure sine)\n', n_p, n_l);

rows = zeros(n_p * n_l, 5);
t_start = tic;
r = 0;
for a = 1:n_l
    sc.L_up = L_LEVELS_UH(a) * 1e-6;
    for k = 1:n_p
        sc.R_L = VDC ^ 2 / (p_kw(k) * 1000);
        res = run_scenario(sc, MODEL, cfg.sim);
        p_meas = mean(sum(double(res.v) .* double(res.i), 2)) / 1000;
        ratio = dip_ratio(double(res.i(:, 1)), N_PER_PERIOD);
        r = r + 1;
        rows(r, :) = [L_LEVELS_UH(a), sc.R_L, p_kw(k), p_meas, ratio];
    end
    fprintf('L_up %d uH done, elapsed %.1f min\n', L_LEVELS_UH(a), toc(t_start) / 60);
end

% Save every run
fid = fopen(OUT_FILE, 'w');
fprintf(fid, 'L_up_uH,R_L_ohm,P_nom_kW,P_meas_kW,dip_ratio\n');
fprintf(fid, '%g,%.3f,%.3f,%.4f,%.5f\n', rows');
fclose(fid);
fprintf('Saved %s: %d runs\n', OUT_FILE, r);

% Boundary per L_up level
fprintf('=== Boundary: dip ratio first above %.0f %% of peak ===\n', 100 * DIP_THRESHOLD);
for a = 1:n_l
    sel = rows(:, 1) == L_LEVELS_UH(a);
    p = rows(sel, 3);
    pm = rows(sel, 4);
    q = rows(sel, 5);
    k = find(q > DIP_THRESHOLD, 1);
    if isempty(k) || k == 1
        fprintf('L_up %d uH: no crossing inside %.2f-%.2f kW\n', L_LEVELS_UH(a), P_MIN_KW, P_MAX_KW);
        continue;
    end
    f = (DIP_THRESHOLD - q(k - 1)) / (q(k) - q(k - 1));
    p_b = p(k - 1) + f * (p(k) - p(k - 1));
    pm_b = pm(k - 1) + f * (pm(k) - pm(k - 1));
    fprintf('L_up %d uH: P_nom %.2f kW (R_L %.1f ohm), measured P %.2f kW\n', ...
        L_LEVELS_UH(a), p_b, VDC ^ 2 / (p_b * 1000), pm_b);
end
end


function ratio = dip_ratio(i_r, n_per_period)
% Lowest current between the two humps of the positive half-cycle, divided
% by the peak. The window holds whole periods, so average them into one cycle.
cyc = mean(reshape(i_r, n_per_period, []), 2);
% Start the cycle at the negative peak, so the positive half is not split
[~, k_min] = min(cyc);
cyc = circshift(cyc, 1 - k_min);
peak = max(cyc);
on = find(cyc > 0.01 * peak);
first = on(1);
last = on(end);
mid = round((first + last) / 2);
[~, k1] = max(cyc(first:mid));
k1 = first + k1 - 1;
[~, k2] = max(cyc(mid:last));
k2 = mid + k2 - 1;
ratio = min(cyc(k1:k2)) / peak;
end
