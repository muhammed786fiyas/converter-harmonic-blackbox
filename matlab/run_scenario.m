function res = run_scenario(sc, model)
% RUN_SCENARIO  Simulate one scenario and return the steady-state window.
%   res = run_scenario(sc, model) sets the model variables from the
%   scenario struct sc (see sample_scenario), runs the simulation, and
%   returns res.t, res.v (N x 3, v_r v_y v_b) and res.i (N x 3, i_r i_y i_b).

R_UP = 0.25;
VC0 = 559;          % pre-charge DC capacitor near the expected bus voltage
F0 = 50;
STOP_TIME = 0.3;
T_DISCARD = 0.1;    % transient settles in < 0.04 s even at RL = 720 ohm
N_WIN = 20000;      % 10 periods at the 1e-5 s step
DECIM = 5;          % keep every 5th sample (5e-5 s, 400 per period) to keep files small

% Phase Y and B shift by -120*h and -240*h degrees
ph_y = sc.phase_r - 2 * pi / 3 * sc.H;
ph_b = sc.phase_r - 4 * pi / 3 * sc.H;

in = Simulink.SimulationInput(model);
in = in.setVariable('V_amp', sc.amp);
in = in.setVariable('W_h', 2 * pi * F0 * sc.H);
in = in.setVariable('PH_r', sc.phase_r);
in = in.setVariable('PH_y', ph_y);
in = in.setVariable('PH_b', ph_b);
in = in.setVariable('R_up', R_UP);
in = in.setVariable('L_up', sc.L_up);
in = in.setVariable('R_L', sc.R_L);
in = in.setVariable('Vc0', VC0);
in = in.setModelParameter('StopTime', num2str(STOP_TIME));

simOut = sim(in);
if ~isempty(simOut.ErrorMessage)
    error('run_scenario:simFailed', '%s', simOut.ErrorMessage);
end

res = extract_window(simOut, T_DISCARD, N_WIN, DECIM);
end


function res = extract_window(simOut, t_discard, n_win, decim)
% Cut the steady-state window out of the logged timeseries.
names = {'v_r', 'v_y', 'v_b', 'i_r', 'i_y', 'i_b'};
t = simOut.get('i_r').Time;
k0 = find(t >= t_discard - 1e-9, 1);
if isempty(k0) || k0 + n_win - 1 > numel(t)
    error('run_scenario:shortRun', 'Logged signal too short for the window.');
end
idx = k0 : decim : k0 + n_win - 1;

w = zeros(numel(idx), 6, 'single');
for k = 1:6
    d = squeeze(simOut.get(names{k}).Data);
    w(:, k) = single(d(idx));
end
res.t = t(idx) - t(k0);
res.v = w(:, 1:3);
res.i = w(:, 4:6);
end