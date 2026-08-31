:- use_module(library(clpfd)).

% Coordinate frame: CARTESIAN. X increases to the RIGHT, Y increases UPWARD
% (so "above" means larger Y). This is the standard math convention; the grid
% renderer (run_coords_modes._format_coords) inverts Y back to top-down Row
% numbering so the model-facing Row/Col output is unchanged.

make_objs([], []).
make_objs([N|Ns], [o(N,X,Y)|Os]) :-
    X in 0..100,
    Y in 0..100,
    make_objs(Ns, Os).

xy([o(N,X,Y)|_], N, X, Y).
xy([_|T], N, X, Y) :- xy(T, N, X, Y).

% left/right: X_left < X_right (already Cartesian).
left(Objs,A,B)         :- xy(Objs,A,X1,Y1), xy(Objs,B,X2,Y2), Y1 #= Y2, X1 + 1 #= X2.
right(Objs,A,B)        :- left(Objs,B,A).
% above: A above B => Y_A > Y_B (Cartesian: up = +Y).
above(Objs,A,B)        :- xy(Objs,A,X1,Y1), xy(Objs,B,X2,Y2), Y1 #= Y2 + 1, X1 #= X2.
below(Objs,A,B)        :- above(Objs, B, A).
% lower_left: A below-and-left of B => Y_A < Y_B, X_A < X_B.
lower_left(Objs,A,B)   :- xy(Objs,A,X1,Y1), xy(Objs,B,X2,Y2), Y1 + 1 #= Y2, X1 + 1 #= X2.
% lower_right: A below-and-right of B => Y_A < Y_B, X_A > X_B.
lower_right(Objs,A,B)  :- xy(Objs,A,X1,Y1), xy(Objs,B,X2,Y2), Y1 + 1 #= Y2, X1 #= X2 + 1.
upper_right(Objs,A,B)  :- lower_left(Objs, B, A).
upper_left(Objs,A,B)   :- lower_right(Objs, B, A).

flatten_vars([], []).
flatten_vars([o(_,X,Y)|T], [X,Y|Vs]) :- flatten_vars(T, Vs).
