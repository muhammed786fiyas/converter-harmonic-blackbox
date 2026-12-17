function sc = sample_scenario(L_up, cfg)
% SAMPLE_SCENARIO  Draw one random operating scenario for the rectifier.
%   sc = sample_scenario(L_up, cfg) returns random harmonic voltage magnitudes
%   and phases (phase R), a random load resistance, and the given L_up (H).
%   cfg is the 'data' part of config.json (written from params.yaml).

H = cfg.harmonics(:)';
V1_PEAK = cfg.v1_peak;      % fundamental phase peak (338 V = 414 V rms line-to-line)
THD_MAX = cfg.thd_max;      % THDv limit (%)
RL_MIN = cfg.R_L_min;
RL_MAX = cfg.R_L_max;

% Harmonic voltage limits, % of fundamental (same in both standards up to h = 13)
limits = zeros(1, numel(H));
limits(H == 5) = 6;
limits(H == 7) = 5;
limits(H == 11) = 3.5;
limits(H == 13) = 3;
if strcmp(cfg.voltage_limits, 'iec')
    % IEC 61000-2-2 Table 1
    high = H >= 17;
    limits(high) = 2.27 * (17 ./ H(high)) - 0.27;   % IEC formula, valid up to h = 49
elseif strcmp(cfg.voltage_limits, 'en50160')
    % EN 50160 Table 1, defined only up to h = 25
    if any(H > 25)
        error('sample_scenario:badLimits', 'EN 50160 limits are defined only up to h = 25');
    end
    limits(H == 17) = 2;
    limits(H == 19 | H == 23 | H == 25) = 1.5;
else
    error('sample_scenario:badLimits', 'Unknown voltage_limits: %s', cfg.voltage_limits);
end

% Uniform magnitude per order; redraw if THDv exceeds the limit
thd = inf;
while thd > THD_MAX
    mag_pct = rand(1, numel(H)) .* limits;
    mag_pct(1) = 100;
    thd = sqrt(sum(mag_pct(2:end) .^ 2));
end

% Fundamental at 0 rad is the phase reference
phase_r = 2 * pi * rand(1, numel(H));
phase_r(1) = 0;

G_MIN = 1 / RL_MAX;
G_MAX = 1 / RL_MIN;
if strcmp(cfg.load_sampling, 'fixed')
    % One operating point for all scenarios (Zanoun et al.: 1.5 kW)
    G = 1 / cfg.R_L_fixed;
elseif strcmp(cfg.load_sampling, 'uniform_P')
    % Uniform in nominal power P = Vdc^2 / RL, i.e. uniform in conductance 1/RL
    G = G_MIN + rand * (G_MAX - G_MIN);
elseif strcmp(cfg.load_sampling, 'light_heavy')
    % A fraction light_fraction of scenarios below light_max_kW, the rest above,
    % uniform in power on each side. light_max_kW is one value for all L_up
    % levels or one per level, in the order of L_up_uH (e.g. the pulsed /
    % continuous conduction boundary from find_ccm_boundary.m).
    % DC power is about Vdc^2 * G with Vdc = 3*sqrt(3)/pi * V1_PEAK (about 559 V).
    vdc = 3 * sqrt(3) / pi * V1_PEAK;
    light_kw = cfg.light_max_kW;
    if numel(light_kw) > 1
        light_kw = light_kw(abs(cfg.L_up_uH * 1e-6 - L_up) < 1e-12);
        if numel(light_kw) ~= 1
            error('sample_scenario:badLight', 'light_max_kW needs one value per L_up level');
        end
    end
    G_LIGHT = light_kw * 1000 / vdc ^ 2;
    if rand < cfg.light_fraction
        G = G_MIN + rand * (G_LIGHT - G_MIN);
    else
        G = G_LIGHT + rand * (G_MAX - G_LIGHT);
    end
else
    error('sample_scenario:badSampling', 'Unknown load_sampling: %s', cfg.load_sampling);
end

sc.H = H;
sc.mag_pct = mag_pct;
sc.amp = V1_PEAK * mag_pct / 100;
sc.phase_r = phase_r;
sc.thd = thd;
sc.R_L = 1 / G;
sc.L_up = L_up;
end
