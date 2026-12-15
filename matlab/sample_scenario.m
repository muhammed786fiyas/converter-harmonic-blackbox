function sc = sample_scenario(L_up)
% SAMPLE_SCENARIO  Draw one random operating scenario for the rectifier.
%   sc = sample_scenario(L_up) returns random harmonic voltage magnitudes
%   and phases (phase R), a random load resistance, and the given L_up (H).

H = [1 5 7 11 13 17 19 23 25];
V1_PEAK = 338;      % fundamental phase peak (414 V rms line-to-line)
THD_MAX = 8;        % IEC 61000-2-2 THDv compatibility level (%)
RL_MIN = 36.75;
RL_MAX = 720;

% IEC 61000-2-2 Table 1 limits, % of fundamental
limits = zeros(1, numel(H));
limits(H == 5) = 6;
limits(H == 7) = 5;
limits(H == 11) = 3.5;
limits(H == 13) = 3;
high = H >= 17;
limits(high) = 2.27 * (17 ./ H(high)) - 0.27;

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

% Uniform in conductance 1/RL, i.e. uniform load power
G = 1 / RL_MAX + rand * (1 / RL_MIN - 1 / RL_MAX);

sc.H = H;
sc.mag_pct = mag_pct;
sc.amp = V1_PEAK * mag_pct / 100;
sc.phase_r = phase_r;
sc.thd = thd;
sc.R_L = 1 / G;
sc.L_up = L_up;
end