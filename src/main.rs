fn main() {
    eevee_eval::cli_run(&[
        ("cart-pole", eevee_eval::scenarios::pole::cart_pole),
        ("cart-pole-nv", eevee_eval::scenarios::pole::cart_pole_nv),
        ("double-pole", eevee_eval::scenarios::pole::double_pole),
        (
            "double-pole-nv",
            eevee_eval::scenarios::pole::double_pole_nv,
        ),
        ("nes-mario", eevee_eval::scenarios::mario::run),
        ("tetris-c", eevee_eval::scenarios::c::run),
        ("tic-tac-toe", eevee_eval::scenarios::board_game::ttt::run),
        ("connect4", eevee_eval::scenarios::board_game::connect4::run),
        ("ataxx", eevee_eval::scenarios::board_game::ataxx::run),
        ("oware", eevee_eval::scenarios::board_game::oware::run),
    ]);
}
